#include "main.hpp"

long double VIP_seq(const std::vector<float>& a, const std::vector<float>& b)
{
    if (a.size() != b.size())
    {
        throw std::runtime_error("Size of vector must be equal");
    }
    else
    {
        long double result = 0.0;
        for(size_t i = 0; i < a.size();++i)
        {
            result += a[i] * b[i];
        }
        return result;
    }
    
}
const char* kernelsource = R"(
__kernel void vector_mul(__global const float* a,__global const float* b,__global float* c)
{
    int id = get_global_id(0);
    c[id] = a[id] * b[id];
}
)";

long double VIP_parallel(const std::vector<float>& a, const std::vector<float>& b)
{
    if (a.size() != b.size())
    {
        throw std::runtime_error("Size of vector must be equal");
    }
    else
    {
        std::vector<cl::Platform> platforms;
        cl::Platform::get(&platforms);

        std::vector<cl::Device> devices;
        platforms[0].getDevices(CL_DEVICE_TYPE_GPU,&devices);

        cl::Context context(devices);

        cl::CommandQueue queue(context,devices[0]);

        cl::Program::Sources sources;
        sources.push_back({kernelsource,strlen(kernelsource)});
        cl::Program program(context, sources);
        program.build(devices);

        cl::Kernel kernel(program,"vector_mul");

        cl::Buffer bufferA(context,CL_MEM_READ_ONLY,sizeof(float) * a.size());
        cl::Buffer bufferB(context,CL_MEM_READ_ONLY,sizeof(float) * a.size());
        cl::Buffer bufferC(context,CL_MEM_WRITE_ONLY,sizeof(float) * a.size());

        queue.enqueueWriteBuffer(bufferA,CL_TRUE,0,sizeof(float) * a.size(),a.data());
        queue.enqueueWriteBuffer(bufferB,CL_TRUE,0,sizeof(float) * a.size(),b.data());

        kernel.setArg(0,bufferA);
        kernel.setArg(1,bufferB);
        kernel.setArg(2,bufferC);

        queue.enqueueNDRangeKernel(kernel,cl::NullRange,cl::NDRange(a.size()),cl::NullRange);

        std::vector<float> c(a.size());
        long double result = 0;
        for(size_t i = 0; i < c.size();++i)
        {
            result = c[i];
        }

        return 0,0;
    }
}