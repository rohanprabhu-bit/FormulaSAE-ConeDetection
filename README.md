Formula SAE Cone Detection

This is a C++ project I made for Ohio State's Formula SAE Autonomous team. It uses OpenCV to detect blue and yellow cones in images and videos. The program draws bounding boxes around the cones and saves their locations in JSON files.

Requirements:
C++17
OpenCV
CMake

Running the program: 
cmake -S . -B build
cmake --build build

Image: ./build/main image images/img2.jpg
Video: ./build/main video videos/testvid.mp4

Replace the paths with your own image or video files
Results are saved in the output/ folder

How it works: 
The program resizes each image or video frame to 640×480 and converts it to HSV color space. It then filters for blue and yellow pixels using color thresholds.

OpenCV finds contours around the colored regions and matches the upper and lower sections of cones based on their positions and sizes.

Blue cones are marked with green boxes and yellow cones are marked with red boxes.

Testing:
I tested the program using images from the FSOCO dataset and Formula Student video footage.

In one test the program processed 5,409 video frames in 9.95 seconds averaging about 544 FPS on my Mac.

I also used GitHub Actions to confirm that the program builds and runs on Ubuntu Linux.

Limitations:
The detector sometimes misses smaller or distant cones. It can also incorrectly detect objects with similar colors like yellow safety vests.

References:
FSOCO Dataset
OpenCV