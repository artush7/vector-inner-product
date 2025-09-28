#include <gtest/gtest.h>
#include <chrono>
#include "main.hpp"

TEST(VIP,seq)
{
    const size_t size = 2000000000;
    std::vector<float> a(size);
    std::vector<float> b(size);
    std::vector<float> c(size);
    for(size_t i = 0; i < size;++i)
    {
        a[i] = 0.5 + i;
        b[i] = 2.5 + i;
    }
    auto start = std::chrono::high_resolution_clock::now();

    long double result = VIP_seq(a,b);

    auto end = std::chrono::high_resolution_clock::now();

    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    std::cout << "seq time:" << duration.count() << std::endl;

    VIP_parallel(a,b);
}

TEST(VIP,par)
{
    const size_t size = 2000000000;
    std::vector<float> a(size);
    std::vector<float> b(size);
    std::vector<float> c(size);
    for(size_t i = 0; i < size;++i)
    {
        a[i] = 0.5 + i;
        b[i] = 2.5 + i;
    }

    auto start = std::chrono::high_resolution_clock::now();

    VIP_parallel(a,b);

    auto end = std::chrono::high_resolution_clock::now();

    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    std::cout << "parallel time:" << duration.count() << std::endl;
}