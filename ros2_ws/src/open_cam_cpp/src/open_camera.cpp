#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <string>

namespace
{
struct Options
{
  std::string device = "2";
  int width = 640;
  int height = 480;
  double fps = 30.0;
  bool mirror = false;
  std::string window_name = "OpenCV Camera";
};

Options parseArgs(int argc, char ** argv)
{
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&](std::string & out) {
        if (i + 1 >= argc) {throw std::runtime_error("missing value for " + arg);}
        out = argv[++i];
      };
    if (arg == "--device") {value(opt.device);} else if (arg == "--width") {
      std::string v; value(v); opt.width = std::stoi(v);
    } else if (arg == "--height") {
      std::string v; value(v); opt.height = std::stoi(v);
    } else if (arg == "--fps") {
      std::string v; value(v); opt.fps = std::stod(v);
    } else if (arg == "--mirror") {
      opt.mirror = true;
    } else if (arg == "--window-name") {
      value(opt.window_name);
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "usage: open_camera_cpp [--device 2] [--width 640] "
                << "[--height 480] [--fps 30] [--mirror] "
                << "[--window-name 'OpenCV Camera']\n";
      std::exit(0);
    } else {
      throw std::runtime_error("unknown argument: " + arg);
    }
  }
  return opt;
}
}  // namespace

int main(int argc, char ** argv)
{
  try {
    const Options opt = parseArgs(argc, argv);
    bool is_integer = !opt.device.empty() &&
      std::all_of(opt.device.begin(), opt.device.end(), [](unsigned char c) {return std::isdigit(c);});
    cv::VideoCapture cap;
    if (is_integer) {
      cap.open(std::stoi(opt.device));
    } else {
      cap.open(opt.device);
    }
    if (!cap.isOpened()) {
      std::cerr << "ERROR: cannot open camera/video source: " << opt.device << "\n";
      return 1;
    }
    cap.set(cv::CAP_PROP_FRAME_WIDTH, opt.width);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, opt.height);
    cap.set(cv::CAP_PROP_FPS, opt.fps);
    std::cout << "camera opened: source='" << opt.device << "', size="
              << static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH)) << "x"
              << static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT)) << "\n"
              << "press q or Esc in the window to quit\n";
    cv::Mat frame;
    while (true) {
      if (!cap.read(frame) || frame.empty()) {
        std::cerr << "ERROR: failed to read frame\n";
        break;
      }
      if (opt.mirror) {cv::flip(frame, frame, 1);}
      cv::imshow(opt.window_name, frame);
      const int key = cv::waitKey(1) & 0xFF;
      if (key == 27 || key == 'q') {break;}
    }
    cap.release();
    cv::destroyAllWindows();
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
}
