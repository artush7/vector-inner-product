#include "main.hpp"

long double VIP_seq(const float* __restrict__ a, const float* __restrict__ b, size_t size)
{
    long double result = 0.0;
    #pragma clang loop vectorize(enable) vectorize_width(16) interleave_count(16)
    for (size_t i = 0; i < size; ++i)
    {
        result += (a[i]) * (b[i]);
    }
    return result;
}

struct thread_data
{
    const float* A;
    const float* B;
    size_t size;
    long double sum;
};
const char* kernelsource = R"(
__kernel void vector_mul(__global const float* a,__global const float* b,__global float* c,int chunk)
{
    int id = get_global_id(0);
    int offset = id * chunk;
    float result = 0.0;
    for(int i = offset;i < offset+chunk;++i)
    {
        result += a[i] * b[i];
    }
    c[id] = result;
}
)";

void* thread_func(void* arg)
{
    thread_data* data = static_cast<thread_data*>(arg);
    data->sum = VIP_seq(data->A, data->B, data->size);
    return nullptr;
}


long double VIP_parallel(const std::vector<float>& a, const std::vector<float>& b)
{
    if (a.size() != b.size())
        throw std::runtime_error("Size of vectors must be equal");

    size_t half = a.size() / 2;

    const std::vector<float> a_half_CPU(a.begin(), a.begin() + half);
    const std::vector<float> b_half_CPU(b.begin(), b.begin() + half);

    const std::vector<float> a_half_GPU(a.begin() + half, a.end());
    const std::vector<float> b_half_GPU(b.begin() + half, b.end());

    const int thread_count = 12;
    size_t chunk_size = a_half_CPU.size() / thread_count;
    pthread_t threads[thread_count];
    thread_data* data = new thread_data[thread_count];

    for (int i = 0; i < thread_count; ++i)
    {
        int offset = i * chunk_size;
        size_t size = (i == thread_count - 1)
                          ? a_half_CPU.size() - offset
                          : chunk_size;

        data[i].A = a_half_CPU.data() + offset;
        data[i].B = b_half_CPU.data() + offset;
        data[i].size = size;
        data[i].sum = 0.0;

        pthread_create(&threads[i], nullptr, thread_func, &data[i]);
    }

    long double cpu_sum = 0.0;
    for (int i = 0; i < thread_count; ++i)
    {
        pthread_join(threads[i], nullptr);
        cpu_sum += data[i].sum;
    }


    int chunksize = a_half_GPU.size() / 2048;
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    if (platforms.empty())
        throw std::runtime_error("platforms not found");

    std::vector<cl::Device> devices;
    platforms[0].getDevices(CL_DEVICE_TYPE_GPU,&devices);
    if (devices.empty())
        throw std::runtime_error("GPU device not found");

    cl::Context context(devices);

    cl::CommandQueue queue(context,devices[0]);

    cl::Program::Sources sources;
    sources.push_back({kernelsource,strlen(kernelsource)});
    cl::Program program(context, sources);
    program.build(devices);

    cl::Kernel kernel(program,"vector_mul");

    cl::Buffer bufferA(context,CL_MEM_READ_ONLY,sizeof(float) * a_half_GPU.size());
    cl::Buffer bufferB(context,CL_MEM_READ_ONLY,sizeof(float) * a_half_GPU.size());
    cl::Buffer bufferC(context,CL_MEM_WRITE_ONLY,sizeof(float) * 2048);

    queue.enqueueWriteBuffer(bufferA,CL_TRUE,0,sizeof(float) * a_half_GPU.size(),a_half_GPU.data());
    queue.enqueueWriteBuffer(bufferB,CL_TRUE,0,sizeof(float) * a_half_GPU.size(),b_half_GPU.data());

    kernel.setArg(0,bufferA);
    kernel.setArg(1,bufferB);
    kernel.setArg(2,bufferC);
    kernel.setArg(3,chunksize);

    queue.enqueueNDRangeKernel(kernel,cl::NullRange,cl::NDRange(2048),cl::NullRange);

    std::vector<float> c_half_GPU(2048);
    queue.enqueueReadBuffer(bufferC, CL_TRUE, 0, sizeof(float) * 2048, c_half_GPU.data());

    long double gpu_sum = 0.0;
    for (size_t i = 0;i < c_half_GPU.size();++i)
    {
        gpu_sum += c_half_GPU[i];
    }
        

    return cpu_sum + gpu_sum;
}

