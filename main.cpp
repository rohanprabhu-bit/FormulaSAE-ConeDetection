#include <opencv2/opencv.hpp>
#include <iostream>

using namespace std;
using namespace cv;

int main() {

    string imageName = "img2";
    string imageType = ".jpg";
    string imageResultType = ".png";
    Mat image = imread("images/" + imageName + imageType);

    if (image.empty()) {
        cout << "No image" << endl;
        return 1;
    }

    cout << "Height: " << image.rows << endl;
    cout << "Width: " << image.cols << endl;

    Mat hsv;
    cvtColor(image, hsv, COLOR_BGR2HSV);

    Scalar lowerBlue(100, 100, 50);
    Scalar upperBlue(130, 255, 255);

    Scalar lowerYellow(15, 100, 100);
    Scalar upperYellow(40, 255, 255);

    Mat yellowMask;
    inRange(hsv, lowerYellow, upperYellow, yellowMask);

    Mat blueMask;   
    inRange(hsv, lowerBlue, upperBlue, blueMask);

    vector<vector<Point>> blueContours;

    findContours(blueMask, blueContours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    for (int i = 0; i < blueContours.size(); i++) {
        if (contourArea(blueContours[i]) < 40) {
                continue;
        }

        Rect box = boundingRect(blueContours[i]);

        rectangle(image, box, Scalar(255, 0, 0), 2);

    }


    
    vector<vector<Point>> yellowContours;

    findContours(yellowMask, yellowContours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    
    for (int i = 0; i < yellowContours.size(); i++) {
        if (contourArea(yellowContours[i]) < 40) {
                continue;
        }

        Rect box = boundingRect(yellowContours[i]);

        rectangle(image, box, Scalar(0, 255, 255), 2);

    }
    

    imwrite("output/contours" + imageResultType, image);

    imwrite("output/blueMask" + imageResultType, blueMask);
    imwrite("output/yellowMask" + imageResultType, yellowMask);

    //imwrite("result" + imageType, image);

    return 0;
}