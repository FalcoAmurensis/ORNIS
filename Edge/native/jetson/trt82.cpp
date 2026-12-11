// Minimal synchronous batch-one TensorRT 8.2 runtime for locally qualified engines.
#include <NvInferRuntime.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

#if NV_TENSORRT_MAJOR != 8 || NV_TENSORRT_MINOR != 2
#error "Build against the JetPack 4 TensorRT 8.2 development headers"
#endif
#if CUDART_VERSION != 10020
#error "Build against JetPack 4 CUDA 10.2"
#endif

namespace {
using namespace nvinfer1;
thread_local char error_text[512] = {};

void message(const char* text) noexcept {
    std::snprintf(error_text, sizeof(error_text), "%s", text);
}

class Logger final : public ILogger {
public:
    void log(Severity severity, const char* text) noexcept override {
        if (severity <= Severity::kERROR) message(text);
    }
};
Logger logger;

void require(bool condition, const char* msg) {
    if (!condition) throw std::runtime_error(msg);
}

void cuda_check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

class Session {
public:
    std::unique_ptr<IRuntime> runtime;
    std::unique_ptr<ICudaEngine> engine;
    std::unique_ptr<IExecutionContext> context;
    int input{-1}, output{-1};
    size_t counts[2]{};
    void* buffers[2]{};

    void initialize(const void* data, size_t size) {
        cuda_check(cudaSetDevice(0));
        // Match trtexec on JetPack 4. Only the system-provided registry is used.
        static const bool plugins_ready = initLibNvInferPlugins(&logger, "");
        require(plugins_ready, "Could not initialize TensorRT built-in plugins");
        runtime.reset(createInferRuntime(logger));
        require(bool(runtime), "Could not create TensorRT runtime");
        engine.reset(runtime->deserializeCudaEngine(data, size));
        require(bool(engine), error_text[0] ? error_text : "Could not deserialize engine");
        require(!engine->hasImplicitBatchDimension() && engine->getNbBindings() == 2
                && engine->getNbOptimizationProfiles() == 1, "Expected two explicit-batch bindings and one profile");
        for (int i = 0; i < 2; ++i) {
            require(engine->getBindingDataType(i) == DataType::kFLOAT
                    && engine->getBindingFormat(i) == TensorFormat::kLINEAR
                    && engine->getLocation(i) == TensorLocation::kDEVICE
                    && engine->isExecutionBinding(i) && !engine->isShapeBinding(i),
                    "Expected linear FP32 device execution bindings");
            const auto dims = engine->getBindingDimensions(i);
            require(dims.nbDims > 0 && dims.nbDims <= 4, "Expected one to four fixed dimensions");
            size_t count = 1;
            for (int d = 0; d < dims.nbDims; ++d) {
                require(dims.d[d] > 0 && count <= std::numeric_limits<size_t>::max()
                        / sizeof(float) / static_cast<size_t>(dims.d[d]), "Invalid or dynamic binding shape");
                count *= static_cast<size_t>(dims.d[d]);
            }
            counts[i] = count;
            if (engine->bindingIsInput(i)) input = i;
            else output = i;
        }
        require(input >= 0 && output >= 0, "Expected one input and one output");
    }

    void run(const float* src, size_t nsrc, float* dst, size_t ndst) {
        require(nsrc == counts[input] && ndst == counts[output], "Host and engine tensor sizes differ");
        cuda_check(cudaSetDevice(0));
        if (!context) context.reset(engine->createExecutionContext());
        require(bool(context), "Could not create inference context");
        for (int i = 0; i < 2; ++i) {
            if (!buffers[i]) cuda_check(cudaMalloc(&buffers[i], sizeof(float) * counts[i]));
        }
        cuda_check(cudaMemcpy(buffers[input], src, nsrc * sizeof(float), cudaMemcpyHostToDevice));
        require(context->executeV2(buffers), error_text[0] ? error_text : "TensorRT executeV2 failed");
        cuda_check(cudaMemcpy(dst, buffers[output], ndst * sizeof(float), cudaMemcpyDeviceToHost));
    }

    ~Session() {
        cudaSetDevice(0);
        context.reset();
        for (auto ptr : buffers) if (ptr) cudaFree(ptr);
        // unique_ptr members destroy the engine before the runtime.
    }
};
}

extern "C" {
int bc_abi() noexcept { return 1; }
int bc_compiled_trt() noexcept { return NV_TENSORRT_VERSION; }
int bc_loaded_trt() noexcept { return getInferLibVersion(); }
int bc_loaded_cuda() noexcept {
    int version = 0;
    return cudaRuntimeGetVersion(&version) == cudaSuccess ? version : 0;
}
const char* bc_error() noexcept { return error_text; }

void* bc_open(const void* bytes, size_t size) noexcept {
    try {
        error_text[0] = 0;
        require(bytes && size, "Empty engine");
        std::unique_ptr<Session> session(new Session);
        session->initialize(bytes, size);
        return session.release();
    } catch (const std::exception& e) { message(e.what()); }
      catch (...) { message("Unknown engine initialization error"); }
    return nullptr;
}

int bc_binding(void* ptr, int is_input, char* name, size_t capacity, int32_t* shape) noexcept {
    auto session = static_cast<Session*>(ptr);
    if (!session || !name || !shape || !capacity) return -1;
    const int i = is_input ? session->input : session->output;
    const char* binding_name = session->engine->getBindingName(i);
    if (!binding_name || std::strlen(binding_name) >= capacity) { message("Invalid binding name"); return -1; }
    std::strcpy(name, binding_name);
    const auto dims = session->engine->getBindingDimensions(i);
    for (int d = 0; d < dims.nbDims; ++d) shape[d] = dims.d[d];
    return dims.nbDims;
}

int bc_run(void* ptr, const float* input, size_t ninput, float* output, size_t noutput) noexcept {
    try {
        error_text[0] = 0;
        require(ptr && input && output, "Missing execution handle or buffers");
        static_cast<Session*>(ptr)->run(input, ninput, output, noutput);
        return 0;
    } catch (const std::exception& e) { message(e.what()); }
      catch (...) { message("Unknown inference error"); }
    return -1;
}

void bc_close(void* ptr) noexcept { delete static_cast<Session*>(ptr); }
}
