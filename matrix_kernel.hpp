#pragma once

#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>
#include <string_view>

namespace matrix_kernel {

inline constexpr double defaultWaveNumber = 4.;
inline constexpr double defaultLengthScale = 0.5;

struct Helmholtz {
  double waveNumber = defaultWaveNumber;
  double diagonal = 1.;

  double real(double distance) const {
    return distance == 0. ? diagonal : -std::cos(waveNumber * distance) / distance;
  }

  std::complex<double> operator()(double distance) const {
    if (distance == 0.) return {diagonal, 0.};
    const double phase = waveNumber * distance;
    return std::complex<double>(-std::cos(phase), std::sin(phase)) / distance;
  }
};

class Gaussian {
  double denominator;

public:
  explicit Gaussian(double lengthScale = defaultLengthScale) : denominator(2. * lengthScale * lengthScale) {
    if (lengthScale <= 0. || !std::isfinite(denominator) || denominator <= 0.)
      throw std::invalid_argument("length_scale must be positive with finite, nonzero 2*l^2");
  }

  double real(double distance) const {
    return std::exp(-(distance * distance) / denominator);
  }

  std::complex<double> operator()(double distance) const {
    return {real(distance), 0.};
  }
};

class Kernel {
  bool useGaussian = false;
  Helmholtz helmholtz;
  Gaussian gaussian;

  static double parseFinite(std::string_view text, std::string_view name) {
    const std::string value(text);
    std::size_t consumed = 0;
    const double parsed = std::stod(value, &consumed);
    if (consumed != value.size() || !std::isfinite(parsed))
      throw std::invalid_argument(std::string(name) + " must be finite: " + value);
    return parsed;
  }

public:
  const char* name() const { return useGaussian ? "Gauss" : "Helmholtz"; }

  double real(double distance) const {
    return useGaussian ? gaussian.real(distance) : helmholtz.real(distance);
  }

  std::complex<double> operator()(double distance) const {
    return useGaussian ? gaussian(distance) : helmholtz(distance);
  }

  bool parseArgument(std::string_view argument) {
    const auto equals = argument.find('=');
    if (equals == std::string_view::npos) return false;
    return parseOption(argument.substr(0, equals), argument.substr(equals + 1));
  }

  bool parseOption(std::string_view key, std::string_view value) {
    if (key == "kernel") {
      if (value.empty() || (value.front() != 'G' && value.front() != 'H'))
        throw std::invalid_argument("kernel must start with G (Gauss) or H (Helmholtz)");
      useGaussian = value.front() == 'G';
    } else if (key == "wave_number") {
      helmholtz.waveNumber = parseFinite(value, key);
    } else if (key == "length_scale") {
      gaussian = Gaussian(parseFinite(value, key));
    } else {
      return false;
    }
    return true;
  }
};

static inline double evaluateReal(const Helmholtz& evaluate, double distance) {
  return evaluate.real(distance);
}

static inline double evaluateReal(const Gaussian& evaluate, double distance) {
  return evaluate.real(distance);
}

static inline double evaluateReal(const Kernel& evaluate, double distance) {
  return evaluate.real(distance);
}

template <class Evaluate>
static inline double evaluateReal(const Evaluate& evaluate, double distance) {
  return std::real(evaluate(distance));
}

} // namespace matrix_kernel
