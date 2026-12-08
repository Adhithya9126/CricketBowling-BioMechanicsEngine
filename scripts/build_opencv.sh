#!/bin/bash
set -e
echo "==== Cloning OpenCV 4.9.0 ===="
cd /tmp
rm -rf opencv
git clone --depth 1 --branch 4.9.0 https://github.com/opencv/opencv.git
cd opencv
mkdir build
cd build
echo "==== Configuring OpenCV ===="
cmake -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DBUILD_LIST=core,imgproc,dnn,videoio,highgui \
      -DBUILD_opencv_apps=OFF \
      -DBUILD_SHARED_LIBS=ON \
      -DBUILD_EXAMPLES=OFF \
      -DBUILD_TESTS=OFF \
      -DBUILD_PERF_TESTS=OFF \
      -DBUILD_DOCS=OFF \
      -DWITH_CUDA=OFF \
      -DWITH_OPENCL=OFF \
      -DWITH_IPP=OFF \
      -DWITH_TBB=OFF \
      -DWITH_EIGEN=OFF \
      -DWITH_V4L=OFF \
      -DWITH_GTK=ON \
      ..
echo "==== Compiling OpenCV ===="
make -j$(nproc)
echo "==== Installing OpenCV ===="
make install
ldconfig
echo "==== OpenCV Installation Complete! ===="
