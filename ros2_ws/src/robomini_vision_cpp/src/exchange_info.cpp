#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/header.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <robomini_interfaces/msg/gimbal_to_vision.hpp>
#include <robomini_interfaces/msg/vision_to_gimbal.hpp>
#include <robomini_interfaces/msg/rune_state.hpp>

#include <algorithm>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <memory>
#include <optional>
#include <string>

#include "robomini_vision_cpp/processing.hpp"

using std::placeholders::_1;

class VisionCpp : public rclcpp::Node
{
public:
  VisionCpp() : Node("robomini_vision_cpp")
  {
    declare_parameter("side", "blue");
    declare_parameter("mode", 0);
    declare_parameter("ball_speed", 12.0);
    declare_parameter("lead_time", 0.06);
    declare_parameter("ekf_lead_time", 0.20);
    declare_parameter("ekf_init_seconds", 2.5);
    declare_parameter("ekf_settle_seconds", 1.5);
    declare_parameter("stable_seconds", 0.6);
    declare_parameter("lost_grace_seconds", 0.2);
    declare_parameter("track_tolerance", 0.04);
    declare_parameter("fire", true);
    declare_parameter("fire_tolerance", 0.022);
    declare_parameter("window", 60);
    declare_parameter("min_length", 20);
    declare_parameter("ekf_r", 0.01);
    declare_parameter("ekf_a0", 0.0);
    declare_parameter("ekf_w0", 0.0);
    declare_parameter("rune_mode", "big");
    declare_parameter("ekf_q_theta", 1e-6);
    declare_parameter("ekf_q_a", 1e-8);
    declare_parameter("ekf_q_w", 1e-10);
    declare_parameter("ekf_q_lambda", 1e-8);
    declare_parameter("fixed_pred_time", 0.1);
    declare_parameter("transpose_time", 0.05);
    declare_parameter("target_timeout_seconds", 2.8);
    declare_parameter("debug_image", true);
    declare_parameter("debug_rate", 10.0);
    declare_parameter("debug_compare", false);
    declare_parameter("record_csv", false);
    declare_parameter("record_path", "/tmp/rune_angles_cpp.csv");

    side_ = get_parameter("side").as_string();
    mode_ = get_parameter("mode").as_int();
    fire_enabled_ = get_parameter("fire").as_bool();
    debug_image_ = get_parameter("debug_image").as_bool();
    record_csv_ = get_parameter("record_csv").as_bool();
    record_path_ = get_parameter("record_path").as_string();
    debug_period_ = 1.0 / std::max(1.0, get_parameter("debug_rate").as_double());

    const auto a0v = get_parameter("ekf_a0").as_double();
    const auto w0v = get_parameter("ekf_w0").as_double();
    std::optional<double> a0 = a0v > 0 ? std::optional<double>(a0v) : std::nullopt;
    std::optional<double> w0 = w0v > 0 ? std::optional<double>(w0v) : std::nullopt;
    const std::vector<double> q = {
      get_parameter("ekf_q_theta").as_double(),
      get_parameter("ekf_q_a").as_double(),
      get_parameter("ekf_q_w").as_double(),
      get_parameter("ekf_q_lambda").as_double()};

    processor_ = std::make_unique<robomini_vision_cpp::RuneProcessor>(
      side_, mode_, get_parameter("ball_speed").as_double(),
      get_parameter("lead_time").as_double(),
      get_parameter("ekf_lead_time").as_double(),
      get_parameter("ekf_init_seconds").as_double(),
      get_parameter("ekf_settle_seconds").as_double(),
      get_parameter("stable_seconds").as_double(),
      get_parameter("lost_grace_seconds").as_double(),
      get_parameter("track_tolerance").as_double(),
      fire_enabled_, get_parameter("fire_tolerance").as_double(),
      get_parameter("window").as_int(), get_parameter("min_length").as_int(),
      get_parameter("ekf_r").as_double(), a0, w0,
      get_parameter("rune_mode").as_string(), q,
      get_parameter("fixed_pred_time").as_double(),
      get_parameter("transpose_time").as_double(),
      get_parameter("target_timeout_seconds").as_double(), debug_image_);

    pub_cmd_ = create_publisher<robomini_interfaces::msg::VisionToGimbal>("/vision_to_gimbal", 10);
    pub_pose_ = create_publisher<geometry_msgs::msg::PoseStamped>("/vision/target_pose", 10);
    pub_fire_ = create_publisher<std_msgs::msg::Bool>("/vision/fire", 10);
    pub_debug_ = create_publisher<sensor_msgs::msg::Image>("/vision/debug_image", 5);

    sub_image_ = create_subscription<sensor_msgs::msg::Image>("/camera/image_raw",
      rclcpp::SensorDataQoS(), std::bind(&VisionCpp::onImage, this, _1));
    sub_info_ = create_subscription<sensor_msgs::msg::CameraInfo>("/camera/camera_info",
      rclcpp::SensorDataQoS(), std::bind(&VisionCpp::onCameraInfo, this, _1));
    sub_gimbal_ = create_subscription<robomini_interfaces::msg::GimbalToVision>(
      "/gimbal_to_vision", 10, std::bind(&VisionCpp::onGimbal, this, _1));
    sub_rune_ = create_subscription<robomini_interfaces::msg::RuneState>(
      "/rune/state", 10, std::bind(&VisionCpp::onRune, this, _1));
    if (record_csv_) {
      csv_.open(record_path_, std::ios::out | std::ios::trunc);
      if (csv_) {
        csv_ << "wall_time,image_stamp_sec,image_stamp_nsec,gt_stamp_sec,gt_stamp_nsec,gt_age,"
          << "control_mode,rune_mode,state,gt_rune_mode,gt_theta,obs_theta,pred_now,pred_theta,"
          << "err_obs,err_pred_now,err_pred_theta,horizon,fire,visible,ekf_a,ekf_w,ekf_lambda\n";
        csv_.flush();
      }
    }
    RCLCPP_INFO(get_logger(), "C++ vision ready: side=%s mode=%s rune_mode=%s",
      side_.c_str(), mode_ == 1 ? "EKF" : "LS", get_parameter("rune_mode").as_string().c_str());
  }

private:
  void onCameraInfo(const sensor_msgs::msg::CameraInfo::SharedPtr msg)
  {
    for (size_t i = 0; i < 9; ++i) {k_[i] = msg->k[i];}
    have_k_ = true;
  }
  void onGimbal(const robomini_interfaces::msg::GimbalToVision::SharedPtr msg)
  {
    yaw_ = msg->yaw; pitch_ = msg->pitch; have_gimbal_ = true;
  }
  void onRune(const robomini_interfaces::msg::RuneState::SharedPtr msg)
  {
    gt_theta_.reset();
    for (size_t i = 0; i < msg->target_states.size(); ++i) {
      if (msg->target_states[i] == 1) {gt_theta_ = msg->target_angles[i]; break;}
    }
    gt_stamp_sec_ = msg->stamp.sec;
    gt_stamp_nsec_ = msg->stamp.nanosec;
    gt_mode_ = msg->mode;
    gt_wall_ = std::time(nullptr);
    have_gt_ = true;
  }
  static double wrap(double a) {return std::fmod(a + M_PI, 2.0 * M_PI) - M_PI;}
  void onImage(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    if (!have_k_ || !have_gimbal_) {return;}
    cv::Mat image;
    try {
      image = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8)->image;
    } catch (const std::exception & e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "image decode failed: %s", e.what());
      return;
    }
    const double stamp = static_cast<double>(msg->header.stamp.sec)
      + static_cast<double>(msg->header.stamp.nanosec) * 1e-9;
    const auto upd = processor_->update(image, k_, yaw_, pitch_,
      stamp > 0.0 ? std::optional<double>(stamp) : std::nullopt);
    if (!upd) {return;}

    robomini_interfaces::msg::VisionToGimbal cmd;
    cmd.mode = upd->mode;
    cmd.yaw = upd->yaw;
    cmd.pitch = upd->pitch;
    pub_cmd_->publish(cmd);
    std_msgs::msg::Bool fire; fire.data = upd->fire; pub_fire_->publish(fire);
    if (upd->has_target) {
      geometry_msgs::msg::PoseStamped pose;
      pose.header = msg->header;
      pose.header.frame_id = "world";
      pose.pose.position.x = upd->target[0];
      pose.pose.position.y = upd->target[1];
      pose.pose.position.z = upd->target[2];
      pose.pose.orientation.x = upd->orientation.x();
      pose.pose.orientation.y = upd->orientation.y();
      pose.pose.orientation.z = upd->orientation.z();
      pose.pose.orientation.w = upd->orientation.w();
      pub_pose_->publish(pose);
    }
    if (upd->event) {
      RCLCPP_INFO(get_logger(), "%s", upd->event->c_str());
    }
    const double wall = static_cast<double>(std::time(nullptr));
    if (debug_image_ && !upd->debug.empty() && wall - last_debug_ >= debug_period_) {
      last_debug_ = wall;
      auto out = cv_bridge::CvImage(msg->header, sensor_msgs::image_encodings::BGR8,
        upd->debug).toImageMsg();
      pub_debug_->publish(*out);
    }
    if (record_csv_ && csv_) {
      auto err = [](std::optional<double> a, std::optional<double> b) -> std::optional<double> {
          if (!a || !b) {return std::nullopt;}
          return wrap(*a - *b);
        };
      const auto err_obs = err(upd->obs_theta, gt_theta_);
      const auto err_pn = err(upd->pred_now, gt_theta_);
      const auto err_pt = err(upd->theta, gt_theta_);
      csv_ << std::setprecision(10)
           << wall << "," << msg->header.stamp.sec << "," << msg->header.stamp.nanosec << ","
           << gt_stamp_sec_ << "," << gt_stamp_nsec_ << ","
           << (have_gt_ ? wall - gt_wall_ : 0.0) << ","
           << (mode_ == 1 ? "EKF" : "LS") << ","
           << get_parameter("rune_mode").as_string() << "," << upd->state << ","
           << gt_mode_ << ",";
      if (gt_theta_) {csv_ << *gt_theta_;} csv_ << ",";
      if (upd->obs_theta) {csv_ << *upd->obs_theta;} csv_ << ",";
      if (upd->pred_now) {csv_ << *upd->pred_now;} csv_ << ",";
      if (upd->theta) {csv_ << upd->theta;} csv_ << ",";
      if (err_obs) {csv_ << *err_obs;} csv_ << ",";
      if (err_pn) {csv_ << *err_pn;} csv_ << ",";
      if (err_pt) {csv_ << *err_pt;} csv_ << ",";
      if (upd->horizon) {csv_ << *upd->horizon;} csv_ << ","
           << (upd->fire ? 1 : 0) << "," << (upd->obs_theta ? 1 : 0) << ",";
      if (processor_->fit.x_valid) {
        csv_ << processor_->fit.X[1] << "," << processor_->fit.X[2] << ","
             << processor_->fit.X[3];
      }
      csv_ << "\n";
      csv_.flush();
    }
  }

  std::string side_, record_path_;
  int mode_{0};
  bool fire_enabled_{true}, debug_image_{true}, record_csv_{false};
  double debug_period_{0.1}, last_debug_{0.0};
  bool have_k_{false}, have_gimbal_{false}, have_gt_{false};
  rune_geometry_cpp::Intrinsics k_{};
  double yaw_{0.0}, pitch_{0.0};
  std::optional<double> gt_theta_;
  int gt_stamp_sec_{0}, gt_stamp_nsec_{0};
  std::string gt_mode_;
  double gt_wall_{0.0};
  std::unique_ptr<robomini_vision_cpp::RuneProcessor> processor_;
  std::ofstream csv_;
  rclcpp::Publisher<robomini_interfaces::msg::VisionToGimbal>::SharedPtr pub_cmd_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pub_pose_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr pub_fire_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_debug_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_image_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr sub_info_;
  rclcpp::Subscription<robomini_interfaces::msg::GimbalToVision>::SharedPtr sub_gimbal_;
  rclcpp::Subscription<robomini_interfaces::msg::RuneState>::SharedPtr sub_rune_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<VisionCpp>());
  rclcpp::shutdown();
  return 0;
}
