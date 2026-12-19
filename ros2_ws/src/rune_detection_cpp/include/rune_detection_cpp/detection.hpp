#ifndef RUNE_DETECTION_CPP_DETECTION_HPP
#define RUNE_DETECTION_CPP_DETECTION_HPP

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace rune_detection_cpp
{

struct Bar
{
  double center_x;
  double center_y;
  double area;
};

struct Blade
{
  int state;                  // 1 = pending, 0 = active
  double center_x;
  double center_y;
  int num_bars;
  double area;
  std::vector<Bar> bars;
};

class Detect
{
public:
  explicit Detect(const std::string & team_color = "blue",
    double min_bar_area = 45.0, double max_bar_area = 1000.0,
    double cluster_dist = 85.0);

  cv::Mat getMask(const cv::Mat & img) const;
  std::vector<Bar> getBars(const cv::Mat & img, cv::Mat * mask_out = nullptr) const;
  std::vector<std::vector<Bar>> cluster(const std::vector<Bar> & bars) const;
  std::vector<Blade> detectProcess(const cv::Mat & img) const;

private:
  std::string color_;
  cv::Scalar hsv_lower_;
  cv::Scalar hsv_upper_;
  double min_bar_area_;
  double max_bar_area_;
  double cluster_dist_;
};

cv::Mat drawBlades(const cv::Mat & img, const std::vector<Blade> & blades, int radius = 20);

}  // namespace rune_detection_cpp

#endif  // RUNE_DETECTION_CPP_DETECTION_HPP
