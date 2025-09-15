#pragma once

#include "agilib/math/types.hpp"
#include "agilib/utils/logger.hpp"


namespace agi {

class CubicSpline {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  CubicSpline() = delete;
  CubicSpline(const ArrayVector<>& x, const ArrayVector<>& y);
  virtual ~CubicSpline() = default;

  void fit();
  ArrayVector<3> operator()(const Scalar x) const;

 protected:
  virtual void setBoundaryConditions();

  const ArrayVector<> x_;
  const ArrayVector<> y_;
  const int n_;
  ArrayVector<> a_;
  ArrayVector<> b_;
  ArrayVector<> c_;
  ArrayVector<> d_;
  ArrayVector<> h_;

  ArrayVector<> p0_;
  ArrayVector<> p1_;
  ArrayVector<> m_;

  bool valid_ = false;

  Logger logger_{"CubicSpline"};
};


class ClampedCubicSpline : public CubicSpline {
 public:
  ClampedCubicSpline(const ArrayVector<>& x, const ArrayVector<>& y)
    : CubicSpline(x, y) {}
  ~ClampedCubicSpline();

 private:
  void setBoundaryConditions() override;
};

}  // namespace agi
