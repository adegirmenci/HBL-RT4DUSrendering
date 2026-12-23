/*
 * Copyright 1993-2014 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

// Simple 3D volume renderer

#ifndef _VOLUMERENDER_KERNEL_CU_
#define _VOLUMERENDER_KERNEL_CU_

#include <stdlib.h>
#include <stdio.h>
#include <iostream>
#include <math.h>
#include <cuda_runtime.h>

#if defined(__has_include)
#if __has_include(<helper_cuda.h>) && __has_include(<helper_math.h>)
#include <helper_cuda.h>
#include <helper_math.h>
#define RT3DUS_HAS_CUDA_HELPERS 1
#endif
#endif

#ifndef RT3DUS_HAS_CUDA_HELPERS
#define checkCudaErrors(val) do { \
    cudaError_t err_ = (val); \
    if (err_ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", \
                (int)err_, cudaGetErrorString(err_), __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

inline __device__ __host__ float3 make_float3(float s) { return make_float3(s, s, s); }
inline __device__ __host__ float3 make_float3(float4 a) { return make_float3(a.x, a.y, a.z); }
inline __device__ __host__ float4 make_float4(float s) { return make_float4(s, s, s, s); }
inline __device__ __host__ float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
inline __device__ __host__ float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
inline __device__ __host__ float3 operator*(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
inline __device__ __host__ float3 operator*(float3 a, float b) { return make_float3(a.x * b, a.y * b, a.z * b); }
inline __device__ __host__ float3 operator/(float3 a, float3 b) { return make_float3(a.x / b.x, a.y / b.y, a.z / b.z); }
inline __device__ __host__ void operator+=(float3 &a, float3 b) { a.x += b.x; a.y += b.y; a.z += b.z; }
inline __device__ __host__ float4 operator+(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
inline __device__ __host__ float4 operator*(float4 a, float b) { return make_float4(a.x * b, a.y * b, a.z * b, a.w * b); }
inline __device__ __host__ void operator*=(float4 &a, float b) { a.x *= b; a.y *= b; a.z *= b; a.w *= b; }
inline __device__ __host__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline __device__ __host__ float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
inline __device__ __host__ float3 normalize(float3 v) { float inv = rsqrtf(dot(v, v)); return v * inv; }
inline __device__ __host__ float3 fminf(float3 a, float3 b) { return make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
inline __device__ __host__ float3 fmaxf(float3 a, float3 b) { return make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
#endif

const unsigned int nTimeFrames = 1;

typedef unsigned int  uint;
typedef unsigned char uchar;

cudaArray *d_volumeArray[nTimeFrames] = {0};
cudaArray *d_transferFuncArray = 0;

cudaTextureObject_t d_volumeTex[nTimeFrames] = {0};
cudaTextureObject_t d_transferTex = 0;
cudaTextureFilterMode g_volumeFilterMode = cudaFilterModeLinear;

typedef unsigned char VolumeType;

cudaChannelFormatDesc channelDesc;

typedef struct
{
    float4 m[3];
} float3x4;

__constant__ float3x4 c_invViewMatrix;  // inverse view matrix

struct Ray
{
    float3 o;   // origin
    float3 d;   // direction
};

// intersect ray with a box
// http://www.siggraph.org/education/materials/HyperGraph/raytrace/rtinter3.htm

__device__
int intersectBox(Ray r, float3 boxmin, float3 boxmax, float *tnear, float *tfar)
{
    // compute intersection of ray with all six bbox planes
    float3 invR = make_float3(1.0f) / r.d;
    float3 tbot = invR * (boxmin - r.o);
    float3 ttop = invR * (boxmax - r.o);

    // re-order intersections to find smallest and largest on each axis
    float3 tmin = fminf(ttop, tbot);
    float3 tmax = fmaxf(ttop, tbot);

    // find the largest tmin and the smallest tmax
    float largest_tmin = fmaxf(fmaxf(tmin.x, tmin.y), fmaxf(tmin.x, tmin.z));
    float smallest_tmax = fminf(fminf(tmax.x, tmax.y), fminf(tmax.x, tmax.z));

    *tnear = largest_tmin;
    *tfar = smallest_tmax;

    return smallest_tmax > largest_tmin;
}

// transform vector by matrix (no translation)
__device__
float3 mul(const float3x4 &M, const float3 &v)
{
    float3 r;
    r.x = dot(v, make_float3(M.m[0]));
    r.y = dot(v, make_float3(M.m[1]));
    r.z = dot(v, make_float3(M.m[2]));
    return r;
}

// transform vector by matrix with translation
__device__
float4 mul(const float3x4 &M, const float4 &v)
{
    float4 r;
    r.x = dot(v, M.m[0]);
    r.y = dot(v, M.m[1]);
    r.z = dot(v, M.m[2]);
    r.w = 1.0f;
    return r;
}

__device__ uint rgbaFloatToInt(float4 rgba)
{
    rgba.x = __saturatef(rgba.x);   // clamp to [0.0, 1.0]
    rgba.y = __saturatef(rgba.y);
    rgba.z = __saturatef(rgba.z);
    rgba.w = __saturatef(rgba.w);
    return (uint(rgba.w*255)<<24) | (uint(rgba.z*255)<<16) | (uint(rgba.y*255)<<8) | uint(rgba.x*255);
}

__global__ void
d_render(uint *d_output, uint imageW, uint imageH,
         float density, float brightness,
         float transferOffset, float transferScale, float lowerThresh,
         cudaTextureObject_t volumeTex, cudaTextureObject_t transferTexObj)
{
    const int maxSteps = 500;
    const float tstep = 0.01f;
    const float opacityThreshold = 0.95f;
    const float3 boxMin = make_float3(-1.0f, -1.0f, -1.0f);
    const float3 boxMax = make_float3(1.0f, 1.0f, 1.0f);

    uint x = blockIdx.x*blockDim.x + threadIdx.x;
    uint y = blockIdx.y*blockDim.y + threadIdx.y;

    if ((x >= imageW) || (y >= imageH)) return;

    float u = (x / (float) imageW)*2.0f-1.0f;
    float v = (y / (float) imageH)*2.0f-1.0f;

    // calculate eye ray in world space
    Ray eyeRay;
    eyeRay.o = make_float3(mul(c_invViewMatrix, make_float4(0.0f, 0.0f, 0.0f, 1.0f)));
    eyeRay.d = normalize(make_float3(u, v, -2.0f));
    eyeRay.d = mul(c_invViewMatrix, eyeRay.d);

    // find intersection with box
    float tnear, tfar;
    int hit = intersectBox(eyeRay, boxMin, boxMax, &tnear, &tfar);

    if (!hit) return;

    if (tnear < 0.0f) tnear = 0.0f;     // clamp to near plane

    // march along ray from front to back, accumulating color with early ray termination
    float4 sum = make_float4(0.0f);
    float t = tnear;
    float3 pos = eyeRay.o + eyeRay.d*t;
    float3 step = eyeRay.d*tstep;
    float invSpan = 1.0f / fmaxf(tfar - tnear, 1e-5f);

    for (int i=0; i<maxSteps; i++)
    {
        // read from 3D texture in [0, 1] normalized coordinates
        float sample = tex3D<float>(volumeTex, pos.x*0.5f+0.5f, pos.y*0.5f+0.5f, pos.z*0.5f+0.5f);

        if (sample > lowerThresh)
        {
            float tfCoord = __saturatef((sample - transferOffset) * transferScale);
            float4 col = tex1D<float4>(transferTexObj, tfCoord);
            col.w *= density;

            // camera-aligned depth cueing: warm rose near (depth=0) -> lavender mid -> cool blue far (depth=1)
            float depth = __saturatef((t - tnear) * invSpan);
            col.x += 0.22f * (1.0f - depth);
            col.z += 0.06f + 0.22f * depth;

            // pre-multiply alpha and apply front-to-back "over" compositing
            col.x *= col.w;
            col.y *= col.w;
            col.z *= col.w;
            sum = sum + col * (1.0f - sum.w);

            if (sum.w > opacityThreshold)
                break;
        }

        t += tstep;

        if (t > tfar) break;

        pos += step;
    }

    sum *= brightness;

    // write output color
    d_output[y*imageW + x] = rgbaFloatToInt(sum);
}

static void createVolumeTextureObjects()
{
    for (unsigned int i = 0; i < nTimeFrames; ++i)
    {
        if (d_volumeTex[i])
        {
            checkCudaErrors(cudaDestroyTextureObject(d_volumeTex[i]));
            d_volumeTex[i] = 0;
        }
        if (!d_volumeArray[i])
            continue;

        cudaResourceDesc resDesc = {};
        resDesc.resType = cudaResourceTypeArray;
        resDesc.res.array.array = d_volumeArray[i];

        cudaTextureDesc texDesc = {};
        texDesc.normalizedCoords = 1;
        texDesc.filterMode = g_volumeFilterMode;
        texDesc.addressMode[0] = cudaAddressModeClamp;
        texDesc.addressMode[1] = cudaAddressModeClamp;
        texDesc.addressMode[2] = cudaAddressModeClamp;
        texDesc.readMode = cudaReadModeNormalizedFloat;

        checkCudaErrors(cudaCreateTextureObject(&d_volumeTex[i], &resDesc, &texDesc, NULL));
    }
}

extern "C"
void setTextureFilterMode(bool bLinearFilter)
{
    g_volumeFilterMode = bLinearFilter ? cudaFilterModeLinear : cudaFilterModePoint;
    createVolumeTextureObjects();
}

extern "C"
void initCuda(void **h_volume, cudaExtent volumeSize)
{
    channelDesc = cudaCreateChannelDesc<VolumeType>();
    for (unsigned int i = 0; i < nTimeFrames; ++i)
    {
        printf("Loading %u...", i);
        checkCudaErrors(cudaMalloc3DArray(&d_volumeArray[i], &channelDesc, volumeSize));
        printf("Malloc success...");
    }
    for (unsigned int i = 0; i < nTimeFrames; ++i)
    {
        cudaMemcpy3DParms copyParams = {0};
        copyParams.srcPtr   = make_cudaPitchedPtr(h_volume[i], volumeSize.width*sizeof(VolumeType), volumeSize.width, volumeSize.height);
        copyParams.dstArray = d_volumeArray[i];
        copyParams.extent   = volumeSize;
        copyParams.kind     = cudaMemcpyHostToDevice;
        printf("Copying data...");
        checkCudaErrors(cudaMemcpy3D(&copyParams));
        printf("Loaded %u.\n", i);
    }
    createVolumeTextureObjects();

    float4 transferFunc[] = {
        {0.0f,    0.0f,    0.0f,    0.0f},
        {0.2500f, 0.2500f, 0.2500f, 1.0f},
        {0.5000f, 0.5000f, 0.5000f, 1.0f},
        {0.7500f, 0.7500f, 0.7500f, 1.0f},
        {1.0000f, 1.0000f, 1.0000f, 1.0f},
    };

    cudaChannelFormatDesc channelDesc2 = cudaCreateChannelDesc<float4>();
    checkCudaErrors(cudaMallocArray(&d_transferFuncArray, &channelDesc2, sizeof(transferFunc)/sizeof(float4), 1));
    checkCudaErrors(cudaMemcpy2DToArray(d_transferFuncArray, 0, 0, transferFunc, sizeof(transferFunc),
                                        sizeof(transferFunc), 1, cudaMemcpyHostToDevice));

    cudaResourceDesc tfResDesc = {};
    tfResDesc.resType = cudaResourceTypeArray;
    tfResDesc.res.array.array = d_transferFuncArray;

    cudaTextureDesc tfTexDesc = {};
    tfTexDesc.normalizedCoords = 1;
    tfTexDesc.filterMode = cudaFilterModeLinear;
    tfTexDesc.addressMode[0] = cudaAddressModeClamp;
    tfTexDesc.readMode = cudaReadModeElementType;

    checkCudaErrors(cudaCreateTextureObject(&d_transferTex, &tfResDesc, &tfTexDesc, NULL));
}

extern "C"
void reinitCuda(void **h_volume, cudaExtent volumeSize)
{
    for (unsigned int i = 0; i < nTimeFrames; ++i)
    {
        if (d_volumeTex[i])
        {
            checkCudaErrors(cudaDestroyTextureObject(d_volumeTex[i]));
            d_volumeTex[i] = 0;
        }
        if (d_volumeArray[i])
        {
            checkCudaErrors(cudaFreeArray(d_volumeArray[i]));
            d_volumeArray[i] = 0;
        }
    }

    channelDesc = cudaCreateChannelDesc<VolumeType>();
    for (unsigned int i = 0; i < nTimeFrames; ++i)
    {
        checkCudaErrors(cudaMalloc3DArray(&d_volumeArray[i], &channelDesc, volumeSize));
    }
    for (unsigned int i = 0; i < nTimeFrames; ++i)
    {
        cudaMemcpy3DParms copyParams = {0};
        copyParams.srcPtr   = make_cudaPitchedPtr(h_volume[i], volumeSize.width*sizeof(VolumeType), volumeSize.width, volumeSize.height);
        copyParams.dstArray = d_volumeArray[i];
        copyParams.extent   = volumeSize;
        copyParams.kind     = cudaMemcpyHostToDevice;
        checkCudaErrors(cudaMemcpy3D(&copyParams));
    }
    createVolumeTextureObjects();
}

extern "C"
void freeCudaBuffers()
{
    for (unsigned int i = 0; i < nTimeFrames; ++i)
    {
        if (d_volumeTex[i])
        {
            checkCudaErrors(cudaDestroyTextureObject(d_volumeTex[i]));
            d_volumeTex[i] = 0;
        }
        if (d_volumeArray[i])
        {
            checkCudaErrors(cudaFreeArray(d_volumeArray[i]));
            d_volumeArray[i] = 0;
        }
    }
    if (d_transferTex)
    {
        checkCudaErrors(cudaDestroyTextureObject(d_transferTex));
        d_transferTex = 0;
    }
    if (d_transferFuncArray)
    {
        checkCudaErrors(cudaFreeArray(d_transferFuncArray));
        d_transferFuncArray = 0;
    }
}


extern "C"
void render_kernel(dim3 gridSize, dim3 blockSize, uint *d_output, uint imageW, uint imageH,
                   float density, float brightness, float transferOffset, float transferScale, float lowerThresh, int currFrame)
{
    unsigned int frameIdx = static_cast<unsigned int>(currFrame) % nTimeFrames;
    d_render<<<gridSize, blockSize>>>(d_output, imageW, imageH, density,
                                      brightness, transferOffset, transferScale, lowerThresh,
                                      d_volumeTex[frameIdx], d_transferTex);
}

extern "C"
void copyInvViewMatrix(float *invViewMatrix, size_t sizeofMatrix)
{
    checkCudaErrors(cudaMemcpyToSymbol(c_invViewMatrix, invViewMatrix, sizeofMatrix));
}


#endif // #ifndef _VOLUMERENDER_KERNEL_CU_
