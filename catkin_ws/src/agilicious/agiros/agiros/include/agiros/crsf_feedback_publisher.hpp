#pragma once

#include <ros/ros.h>

#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "agilib/bridge/crsf/crsf_bridge.hpp"

namespace agi {

class CRSFFeedbackPublisher {
 public:
  CRSFFeedbackPublisher(const ros::NodeHandle& nh, const ros::NodeHandle& pnh);
  ~CRSFFeedbackPublisher();

  void addFeedback(const Feedback& feedback);

 private:
  void processFeedbackThread();
  void processFeedback(const Feedback& feedback);
  ros::NodeHandle nh_;
  ros::NodeHandle pnh_;
  // for CTRL bridge publish the feedback
  ros::Publisher battery_pub_;

  unsigned int seq{0};

  bool shutdown_{false};
  std::vector<Feedback> feedbacks_;
  std::mutex feedback_queue_mtx_;
  std::thread process_feedback_thread_;
  std::mutex process_feedback_mtx_;
  std::condition_variable process_feedback_cv_;
};
}  // namespace agi
