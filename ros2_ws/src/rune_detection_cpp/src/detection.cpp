#include "rune_detection_cpp/detection.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

namespace rune_detection_cpp
{

Detect::Detect(const std::string & team_color, double min_bar_area,
  double max_bar_area, double cluster_dist)
: color_(team_color), min_bar_area_(min_bar_area),
  max_bar_area_(max_bar_area), cluster_dist_(cluster_dist)
{
  if (team_color == "blue") {
    hsv_lower_ = cv::Scalar(93, 120, 150);
    hsv_upper_ = cv::Scalar(117, 255, 255);
  } else if (team_color == "red") {
    hsv_lower_ = cv::Scalar(0, 150, 150);
    hsv_upper_ = cv::Scalar(8, 255, 255);
  } else {
    throw std::runtime_error("unknown team color: " + team_color);
  }
}

cv::Mat Detect::getMask(const cv::Mat & img) const
{
  cv::Mat hsv, mask;
  cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
  cv::inRange(hsv, hsv_lower_, hsv_upper_, mask);
  const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
  cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
  return mask;
}

std::vector<Bar> Detect::getBars(const cv::Mat & img, cv::Mat * mask_out) const
{
  cv::Mat mask = getMask(img);
  if (mask_out != nullptr) {*mask_out = mask;}
  cv::Mat labels, stats, centroids;
  const int count = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
  std::vector<Bar> bars;
  for (int i = 1; i < count; ++i) {
    const int area = stats.at<int>(i, cv::CC_STAT_AREA);
    if (area < min_bar_area_ || area > max_bar_area_) {
      continue;
    }
    bars.push_back(Bar{centroids.at<double>(i, 0), centroids.at<double>(i, 1),
      static_cast<double>(area)});
  }
  return bars;
}

std::vector<std::vector<Bar>> Detect::cluster(const std::vector<Bar> & bars) const
{
  const int n = static_cast<int>(bars.size());
  std::vector<int> parent(n);
  std::iota(parent.begin(), parent.end(), 0);
  auto find = [&](int x) {
      while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
      }
      return x;
    };
  auto unite = [&](int a, int b) {
      const int pa = find(a), pb = find(b);
      if (pa != pb) {parent[pb] = pa;}
    };
  const double dist2 = cluster_dist_ * cluster_dist_;
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const double dx = bars[i].center_x - bars[j].center_x;
      const double dy = bars[i].center_y - bars[j].center_y;
      if (dx * dx + dy * dy <= dist2) {unite(i, j);}
    }
  }
  std::map<int, std::vector<Bar>> groups;
  for (int i = 0; i < n; ++i) {groups[find(i)].push_back(bars[i]);}
  std::vector<std::vector<Bar>> result;
  for (auto & kv : groups) {result.push_back(std::move(kv.second));}
  return result;
}

std::vector<Blade> Detect::detectProcess(const cv::Mat & img) const
{
  std::vector<Blade> blades;
  if (img.empty()) {return blades;}
  const auto bars = getBars(img);
  for (const auto & group : cluster(bars)) {
    const int num_bars = static_cast<int>(group.size());
    if (num_bars < 2 || num_bars > 4) {continue;}
    double area = 0.0, cx = 0.0, cy = 0.0;
    for (const auto & b : group) {
      area += b.area;
      cx += b.area * b.center_x;
      cy += b.area * b.center_y;
    }
    if (area <= 0.0) {continue;}
    Blade blade;
    blade.state = (num_bars == 4) ? 1 : 0;
    blade.center_x = cx / area;
    blade.center_y = cy / area;
    blade.num_bars = num_bars;
    blade.area = area;
    blade.bars = group;
    blades.push_back(std::move(blade));
  }
  std::sort(blades.begin(), blades.end(), [](const Blade & a, const Blade & b) {
      return a.state > b.state;
    });
  return blades;
}

cv::Mat drawBlades(const cv::Mat & img, const std::vector<Blade> & blades, int radius)
{
  cv::Mat out = img.clone();
  for (const auto & blade : blades) {
    const bool is_target = blade.state == 1;
    const std::string text = is_target ? "target" : "over target";
    const cv::Scalar color = is_target ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 165, 255);
    const cv::Point center(static_cast<int>(blade.center_x),
      static_cast<int>(blade.center_y));
    cv::circle(out, center, radius, color, 2);
    cv::putText(out, text, center, cv::FONT_HERSHEY_SIMPLEX, 0.55,
      cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
  }
  return out;
}

}  // namespace rune_detection_cpp
