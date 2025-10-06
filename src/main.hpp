#include <vector>
#include <stdexcept>
#include <iostream>
#include <CL/opencl.hpp>

long double VIP_seq(const float* __restrict__ a, const float* __restrict__ b, size_t size);
long double VIP_parallel(const std::vector<float>& a, const std::vector<float>& b);