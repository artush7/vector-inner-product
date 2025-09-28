#include <vector>
#include <stdexcept>
#include <iostream>
#include <CL/opencl.hpp>

long double VIP_seq(const std::vector<float>& a, const std::vector<float>& b);
long double VIP_parallel(const std::vector<float>& a, const std::vector<float>& b);