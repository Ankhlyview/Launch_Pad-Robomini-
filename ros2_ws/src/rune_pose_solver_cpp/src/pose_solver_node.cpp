#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <robomini_interfaces/msg/gimbal_to_vision.hpp>
#include <rune_pose_solver_interfaces/msg/rune_aim_solution.hpp>

#include <memory>
#include <string>

#include "rune_pose_solver_cpp/pose_solver_core.hpp"

using std::placeholders::_1;

class RunePoseSolverCpp : public rclcpp::Node
{
public:
  RunePoseSolverCpp() : Node("rune_pose_solver_cpp")
  {
    declare_parameter("side", "blue");
    declare_parameter("ball_speed", 12.0);
    declare_parameter("use_gimbal_speed", true);
    declare_parameter("pending_class", "pending");
    declare_parameter("detection_topic", "/rune/detections");
    declare_parameter("camera_info_topic", "/camera/camera_info");
    declare_parameter("gimbal_topic", "/gimbal_to_vision");
    declare_parameter("solution_topic", "/rune/aim_solution");
    side_ = get_parameter("side").as_string();
    ball_speed_ = get_parameter("ball_speed").as_double();
    use_gimbal_speed_ = get_parameter("use_gimbal_speed").as_bool();
    pending_class_ = get_parameter("pending_class").as_string();
    pub_ = create_publisher<rune_pose_solver_interfaces::msg::RuneAimSolution>(
      get_parameter("solution_topic").as_string(), 10);
    sub_det_ = create_subscription<vision_msgs::msg::Detection2DArray>(
      get_parameter("detection_topic").as_string(), 10,
      std::bind(&RunePoseSolverCpp::onDetections, this, _1));
    sub_info_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      get_parameter("camera_info_topic").as_string(), rclcpp::SensorDataQoS(),
      std::bind(&RunePoseSolverCpp::onCameraInfo, this, _1));
    sub_gimbal_ = create_subscription<robomini_interfaces::msg::GimbalToVision>(
      get_parameter("gimbal_topic").as_string(), 10,
      std::bind(&RunePoseSolverCpp::onGimbal, this, _1));
    RCLCPP_INFO(get_logger(), "C++ pose solver ready: side=%s", side_.c_str());
  }

private:
  void onCameraInfo(const sensor_msgs::msg::CameraInfo::SharedPtr msg)
  {
    for (size_t i = 0; i < 9; ++i) {k_[i] = msg->k[i];}
    have_k_ = true;
  }
  void onGimbal(const robomini_interfaces::msg::GimbalToVision::SharedPtr msg)
  {
    yaw_ = msg->yaw; pitch_ = msg->pitch;
    gimbal_speed_ = msg->bullet_speed;
    have_gimbal_ = true;
  }
  void onDetections(const vision_msgs::msg::Detection2DArray::SharedPtr msg)
  {
    if (!have_k_ || !have_gimbal_) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
        "waiting for camera_info and gimbal_to_vision");
      return;
    }
    const vision_msgs::msg::Detection2D * target = nullptr;
    for (const auto & det : msg->detections) {
      for (const auto & r : det.results) {
        if (r.hypothesis.class_id == pending_class_) {target = &det; break;}
      }
      if (target != nullptr) {break;}
    }
    if (target == nullptr) {return;}
    const double speed = (use_gimbal_speed_ && gimbal_speed_ > 0.0) ? gimbal_speed_ : ball_speed_;
    const auto sol = rune_pose_solver_cpp::solveAim(
      target->bbox.center.position.x, target->bbox.center.position.y,
      k_, side_, yaw_, pitch_, speed);
    if (!sol) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
        "pixel ray did not hit target plane");
      return;
    }
    rune_pose_solver_interfaces::msg::RuneAimSolution out;
    out.pose.position.x = sol->target[0];
    out.pose.position.y = sol->target[1];
    out.pose.position.z = sol->target[2];
    const auto & q = sol->orientation;
    out.pose.orientation.x = q.x();
    out.pose.orientation.y = q.y();
    out.pose.orientation.z = q.z();
    out.pose.orientation.w = q.w();
    out.delta_yaw = sol->delta_yaw;
    out.delta_pitch = sol->delta_pitch;
    pub_->publish(out);
  }

  std::string side_, pending_class_;
  double ball_speed_;
  bool use_gimbal_speed_;
  bool have_k_{false}, have_gimbal_{false};
  rune_geometry_cpp::Intrinsics k_{};
  double yaw_{0.0}, pitch_{0.0}, gimbal_speed_{0.0};
  rclcpp::Publisher<rune_pose_solver_interfaces::msg::RuneAimSolution>::SharedPtr pub_;
  rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr sub_det_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr sub_info_;
  rclcpp::Subscription<robomini_interfaces::msg::GimbalToVision>::SharedPtr sub_gimbal_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<RunePoseSolverCpp>());
  rclcpp::shutdown();
  return 0;
}
