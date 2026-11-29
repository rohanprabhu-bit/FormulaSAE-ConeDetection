#include <opencv2/opencv.hpp>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <vector>
#include <string>
#include <filesystem>


using namespace std;
using namespace cv;

struct PairCandidate {
    int topIndex;
    int bottomIndex;
    double score;
};

struct ConeDetection {
    string color;
    Rect box;
};

vector<Rect> matchConePairs(const vector<Rect>& boxes) {

    vector<PairCandidate> candidates;
    vector<Rect> detectedCones;

    for (int i = 0; i < boxes.size(); i++) {
        for (int j = 0; j < boxes.size(); j++) {

            if (i == j) {
                continue;
            }

            Rect top = boxes[i];
            Rect bottom = boxes[j];

            if (top.y >= bottom.y) {
                continue;
            }

            double topCenter = top.x + top.width / 2.0;
            double bottomCenter = bottom.x + bottom.width / 2.0;

            double centerDifference = abs(topCenter - bottomCenter);

            int gap = bottom.y - (top.y + top.height);

            if (gap < 0) {
                continue;
            }

            double maxDifference = max(3.0, bottom.width * 0.35);
            double maxGap = max(3.0, bottom.height * 1.3);

            if (centerDifference > maxDifference) {
                continue;
            }

            if (gap > maxGap) {
                continue;
            }

            if (top.width > bottom.width * 1.2) {
                continue;
            }

            if (bottom.width > top.width * 7.0) {
                continue;
            }

            double alignmentScore = centerDifference / bottom.width;
            double gapScore = double(gap) / bottom.height;
            double widthRatio = double(top.width) / bottom.width;
            double widthScore = abs(widthRatio - 0.6);

            double score = 2.0 * alignmentScore + gapScore + 0.5 * widthScore;

            candidates.push_back({i, j, score});
        }
    }

    sort(candidates.begin(), candidates.end(),
        [](const PairCandidate& a, const PairCandidate& b) {
            return a.score < b.score;
        });

    vector<bool> used(boxes.size(), false);

    for (int i = 0; i < candidates.size(); i++) {

        PairCandidate pair = candidates[i];

        if (used[pair.topIndex] || used[pair.bottomIndex]) {
            continue;
        }

        Rect combined = boxes[pair.topIndex]
                      | boxes[pair.bottomIndex];

        detectedCones.push_back(combined);

        used[pair.topIndex] = true;
        used[pair.bottomIndex] = true;
    }

    return detectedCones;
}

vector<ConeDetection> detectCones(Mat& image) {

    vector<ConeDetection> detections;

    resize(image, image, Size(640, 480));

    Mat hsv;
    cvtColor(image, hsv, COLOR_BGR2HSV);

    Scalar lowerBlue(100, 100, 50);
    Scalar upperBlue(130, 255, 255);

    Scalar lowerYellow(15, 85, 85);
    Scalar upperYellow(40, 255, 255);

    Mat yellowMask;
    inRange(hsv, lowerYellow, upperYellow, yellowMask);

    Mat blueMask;   
    inRange(hsv, lowerBlue, upperBlue, blueMask);

    Mat blueClean;

    Mat kernel = getStructuringElement(MORPH_RECT, Size(1, 3));

    morphologyEx(blueMask, blueClean, MORPH_OPEN, kernel);

    vector<vector<Point>> blueContours; 

    vector<Rect> blueBoxes;

    findContours(blueClean, blueContours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    for (int i = 0; i < blueContours.size(); i++) {
        if (contourArea(blueContours[i]) < 10) {
                continue;
        }

        Rect box = boundingRect(blueContours[i]);
        blueBoxes.push_back(box);

        //rectangle(image, box, Scalar(255, 0, 0), 2);

    }

    vector<Rect> detectedBlueCones = matchConePairs(blueBoxes);

    for (int i = 0; i < detectedBlueCones.size(); i++) {

        Rect box = detectedBlueCones[i];

        rectangle(image, box, Scalar(0, 255, 0), 2);

        detections.push_back({"blue", box}); 

    }


    vector<vector<Point>> yellowContours;

    vector<Rect> yellowBoxes;

    findContours(yellowMask, yellowContours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    
    for (int i = 0; i < yellowContours.size(); i++) {
        if (contourArea(yellowContours[i]) < 10) {
                continue;
        }

        Rect box = boundingRect(yellowContours[i]);
        yellowBoxes.push_back(box);

        //rectangle(image, box, Scalar(0, 255, 255), 2);

    }


    vector<Rect> detectedYellowCones = matchConePairs(yellowBoxes);



    for (int i = 0; i < detectedYellowCones.size(); i++) {

        Rect box = detectedYellowCones[i];

        rectangle(image, box, Scalar(0, 0, 255), 2);

        detections.push_back({"yellow", box});

    }

    return detections;
}

int processVideo(const string& videoPath) {

    VideoCapture video(videoPath);

    if (!video.isOpened()) {
        cout << "Could not open video" << endl;
        return 1;
    }

    filesystem::create_directories("output");

    double fps = video.get(CAP_PROP_FPS);

    if (fps <= 0 || !isfinite(fps)) {
        fps = 30.0;
    }

    VideoWriter writer("output/video_detections.mp4", VideoWriter::fourcc('m', 'p', '4', 'v'), fps, Size(640, 480));

    if (!writer.isOpened()) {
        cout << "Could not create output video" << endl;
        return 1;
    }
    ofstream videoJson("output/video_detections.json");

    if (!videoJson.is_open()) {
        cout << "Could not create video JSON file" << endl;
        return 1;
    }

    videoJson << "[" << endl;

    Mat frame;
    int frameCount = 0;

    while (video.read(frame)) {

        vector<ConeDetection> detections = detectCones(frame);

        if (frameCount > 0) {
            videoJson << "," << endl;
        }

        videoJson << "  {\"frame\": " << frameCount
                << ", \"detections\": [" << endl;

        for (int i = 0; i < detections.size(); i++) {

            ConeDetection cone = detections[i];
            Rect box = cone.box;

            videoJson << "    {\"color\": \"" << cone.color
                    << "\", \"box\": ["
                    << box.x << ", "
                    << box.y << ", "
                    << box.width << ", "
                    << box.height << "]}";

            if (i < detections.size() - 1) {
                videoJson << ",";
            }

            videoJson << endl;
        }

        videoJson << "  ]}";

        writer.write(frame);
        frameCount++;

        if (frameCount % 30 == 0) {
            cout << "Processed " << frameCount << " frames" << endl;
        }
    }

    videoJson << endl << "]" << endl;
    videoJson.close();

    cout << "Video JSON saved to output/video_detections.json" << endl;

    video.release();
    writer.release();

    cout << "Total frames processed: " << frameCount << endl;
    cout << "Video saved to output/video_detections.mp4" << endl;

    return 0;
}

int main(int argc, char* argv[]) {

    if (argc >= 3 && string(argv[1]) == "video") {
        return processVideo(argv[2]);
    }

    /*
    string imageName = "img2";
    string imageType = ".jpg";
    string imageResultType = ".png";
    Mat image = imread("images/" + imageName + imageType);
    */

    string imagePath = "images/img2.jpg";

    if (argc >= 3 && string(argv[1]) == "image") {
        imagePath = argv[2];
    }

    Mat image = imread(imagePath);

    if (image.empty()) {
        cout << "No image" << endl;
        return 1;
    }

    filesystem::create_directories("output");

    vector<ConeDetection> detections = detectCones(image);

    string outputName = filesystem::path(imagePath).stem().string();


    cout << "Height: " << image.rows << endl;
    cout << "Width: " << image.cols << endl;

    ofstream outputFile("output/" + outputName + "_detections.json");

    if (!outputFile.is_open()) {
        cout << "Could not create JSON file" << endl;
        return 1;
    }

    outputFile << "[" << endl;

    for (int i = 0; i < detections.size(); i++) {
        ConeDetection cone = detections[i];
        Rect box = cone.box;

        outputFile << "  {\"color\": \"" << cone.color << "\", ";
        outputFile << "\"box\": ["
                << box.x << ", "
                << box.y << ", "
                << box.width << ", "
                << box.height << "]}";

        if (i < detections.size() - 1) {
            outputFile << ",";
        }

        outputFile << endl;
    }

    outputFile << "]" << endl;
    outputFile.close();

    cout << "Detections saved to output/" << outputName << "_detections.json" << endl;


    imwrite("output/" + outputName + "_detections.png", image);

    return 0;
}