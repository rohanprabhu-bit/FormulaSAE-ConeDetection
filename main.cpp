#include <opencv2/opencv.hpp>
#include <iostream>

using namespace std;
using namespace cv;

int main() {

    Mat image = imread("images/testimg.webp");

    if (image.empty()) {
        cout << "No image" << endl;
        return 1;
    }

    cout << "Height: " << image.rows << endl;
    cout << "Width: " << image.cols << endl;

    imwrite("result.webp", image);


    return 0;
}