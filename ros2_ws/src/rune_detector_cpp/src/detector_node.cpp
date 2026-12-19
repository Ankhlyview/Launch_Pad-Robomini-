#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>
#include <vision_msgs/msg/detection2_d.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <vision_msgs/msg/object_hypothesis_with_pose.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "rune_detection_cpp/detection.hpp"

namespace fs = std::filesystem;
using std::placeholders::_1;

class RuneDetectorCpp : public rclcpp::Node
{
public:
  RuneDetectorCpp() : Node("rune_detector_cpp")
  {
    declare_parameter("input_mode", "auto");
    declare_parameter("image_topic", "/camera/image_raw");
    declare_parameter("image_path", "");
    declare_parameter("color", "blue");
    declare_parameter("min_bar_area", 45.0);
    declare_parameter("max_bar_area", 1000.0);
    declare_parameter("cluster_dist", 85.0);
    declare_parameter("file_period", 0.5);
    declare_parameter("loop_files", true);
    declare_parameter("show_window", true);
    declare_parameter("save_dir", "");
    declare_parameter("publish_debug", true);

    color_ = get_parameter("color").as_string();
    detector_ = std::make_unique<rune_detection_cpp::Detect>(
      color_, get_parameter("min_bar_area").as_double(),
      get_parameter("max_bar_area").as_double(),
      get_parameter("cluster_dist").as_double());
    show_window_ = get_parameter("show_window").as_bool();
    publish_debug_ = get_parameter("publish_debug").as_bool();
    save_dir_ = get_parameter("save_dir").as_string();
    if (!save_dir_.empty()) {fs::create_directories(save_dir_);}
    pub_det_ = create_publisher<vision_msgs::msg::Detection2DArray>("/rune/detections", 10);
    pub_debug_ = create_publisher<sensor_msgs::msg::Image>("/rune/detection/debug_image", 5);

    std::string mode = get_parameter("input_mode").as_string();
    const std::string path = get_parameter("image_path").as_string();
    if (mode == "auto") {mode = path.empty() ? "ros" : "file";}
    if (mode == "file") {
      files_ = collectFiles(path);
      if (files_.empty()) {
        throw std::runtime_error("no image files found at " + path);
      }
      const double period = std::max(0.01, get_parameter("file_period").as_double());
      file_timer_ = create_wall_timer(std::chrono::duration<double>(period),
        std::bind(&RuneDetectorCpp::nextFile, this));
      nextFile();
    } else if (mode == "ros") {
      const auto topic = get_parameter("image_topic").as_string();
      sub_image_ = create_subscription<sensor_msgs::msg::Image>(topic,
        rclcpp::SensorDataQoS(), std::bind(&RuneDetectorCpp::onImage, this, _1));
      RCLCPP_INFO(get_logger(), "ROS image mode: topic=%s, color=%s", topic.c_str(), color_.c_str());
    } else {
      throw std::runtime_error("input_mode must be auto/ros/file");
    }
  }

  ~RuneDetectorCpp() override
  {
    cv::destroyAllWindows();
  }

private:
  std::vector<fs::path> collectFiles(const std::string & path)
  {
    std::vector<fs::path> result;
    const fs::path p(path);
    if (fs::is_regular_file(p)) {result.push_back(p);} else if (fs::is_directory(p)) {
      for (const auto & entry : fs::directory_iterator(p)) {
        if (!entry.is_regular_file()) {continue;}
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" || ext == ".webp") {
          result.push_back(entry.path());
        }
      }
      std::sort(result.begin(), result.end());
    }
    return result;
  }

  void nextFile()
  {
    if (finished_) {return;}
    if (file_index_ >= files_.size()) {
      if (!get_parameter("loop_files").as_bool()) {
        finished_ = true;
        file_timer_->cancel();
        RCLCPP_INFO(get_logger(), "file mode: all images processed");
        return;
      }
      file_index_ = 0;
    }
    const auto path = files_[file_index_++];
    cv::Mat image = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (image.empty()) {
      RCLCPP_WARN(get_logger(), "cannot read image: %s", path.c_str());
      return;
    }
    std_msgs::msg::Header header;
    header.stamp = now();
    header.frame_id = "camera";
    RCLCPP_INFO(get_logger(), "detect: %s", path.c_str());
    process(image, header, path.stem().string());
  }

  void onImage(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    try {
      cv::Mat image = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8)->image;
      process(image, msg->header, "");
    } catch (const std::exception & e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "image decode failed: %s", e.what());
    }
  }

  vision_msgs::msg::Detection2DArray makeDetections(
    const std::vector<rune_detection_cpp::Blade> & blades, const std_msgs::msg::Header & header)
  {
    vision_msgs::msg::Detection2DArray out;
    out.header = header;
    for (const auto & b : blades) {
      vision_msgs::msg::Detection2D det;
      det.header = header;
      det.id = std::to_string(b.num_bars) + "bars";
      det.bbox.center.position.x = b.center_x;
      det.bbox.center.position.y = b.center_y;
      double min_x = 1e9, max_x = -1e9, min_y = 1e9, max_y = -1e9;
      for (const auto & bar : b.bars) {
        min_x = std::min(min_x, bar.center_x); max_x = std::max(max_x, bar.center_x);
        min_y = std::min(min_y, bar.center_y); max_y = std::max(max_y, bar.center_y);
      }
      det.bbox.size_x = std::max(1.0, max_x - min_x);
      det.bbox.size_y = std::max(1.0, max_y - min_y);
      vision_msgs::msg::ObjectHypothesisWithPose hyp;
      hyp.hypothesis.class_id = (b.state == 1) ? "pending" : "active";
      hyp.hypothesis.score = 1.0;
      det.results.push_back(hyp);
      out.detections.push_back(det);
    }
    return out;
  }

  void process(const cv::Mat & image, const std_msgs::msg::Header & header,
    const std::string & source_name)
  {
    const auto blades = detector_->detectProcess(image);
    pub_det_->publish(makeDetections(blades, header));
    cv::Mat annotated = rune_detection_cpp::drawBlades(image, blades);
    const bool has_pending = std::any_of(blades.begin(), blades.end(),
      [](const auto & b) {return b.state == 1;});
    const std::string text = has_pending ? "pending" : "no pending";
    cv::putText(annotated, text, cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX,
      0.7, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
    cv::putText(annotated, text, cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX,
      0.7, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
    if (publish_debug_) {
      auto out = cv_bridge::CvImage(header, sensor_msgs::image_encodings::BGR8, annotated).toImageMsg();
      pub_debug_->publish(*out);
    }
    if (!save_dir_.empty()) {
      std::string name = source_name.empty()
        ? ("frame_" + std::to_string(header.stamp.sec) + "_" + std::to_string(header.stamp.nanosec))
        : source_name;
      cv::imwrite((fs::path(save_dir_) / (name + "_detected.jpg")).string(), annotated);
    }
    if (show_window_) {
      try {
        cv::imshow("rune_detector_cpp", annotated);
        const int key = cv::waitKey(1) & 0xFF;
        if (key == 27 || key == 'q') {rclcpp::shutdown();}
      } catch (const cv::Exception & e) {
        RCLCPP_WARN(get_logger(), "cannot open display: %s", e.what());
        show_window_ = false;
      }
    }
  }

  std::string color_;
  std::unique_ptr<rune_detection_cpp::Detect> detector_;
  bool show_window_{true}, publish_debug_{true}, finished_{false};
  std::string save_dir_;
  std::vector<fs::path> files_;
  size_t file_index_{0};
  rclcpp::TimerBase::SharedPtr file_timer_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_image_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_det_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_debug_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<RuneDetectorCpp>());
  } catch (const std::exception & e) {
    RCLCPP_ERROR(rclcpp::get_logger("rune_detector_cpp"), "%s", e.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
