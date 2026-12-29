// The Metal objects live as long as one Python Renderer. Dispatches are
// synchronous because the CPU draws overlays on the returned RGB buffer.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

@interface OrbitGPU : NSObject {
@public
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> full, distant, output;
}
@end
@implementation OrbitGPU
@end

void *orbit_create(const char *shader, const float *atlas, size_t atlasSize,
                   const float *small, size_t smallSize, char *error, size_t length) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            snprintf(error, length, "No Metal device available");
            return NULL;
        }
        NSError *err = nil;
        OrbitGPU *gpu = [OrbitGPU new];
        gpu->queue = [device newCommandQueue];
        id<MTLLibrary> library = [device newLibraryWithSource:@(shader) options:nil error:&err];
        id<MTLFunction> kernel = [library newFunctionWithName:@"globe"];
        if (kernel) {
            gpu->pipeline = [device newComputePipelineStateWithFunction:kernel error:&err];
        }
        if (!gpu->pipeline || !gpu->queue) {
            snprintf(error, length, "%s", err.localizedDescription.UTF8String ?: "Cannot create Metal pipeline");
            return NULL;
        }
        gpu->full = [device newBufferWithBytes:atlas length:atlasSize options:MTLResourceStorageModeShared];
        gpu->distant = [device newBufferWithBytes:small length:smallSize options:MTLResourceStorageModeShared];
        if (!gpu->full || !gpu->distant) {
            snprintf(error, length, "Cannot allocate Metal atlas buffers");
            return NULL;
        }
        return (__bridge_retained void *)gpu;
    }
}

void orbit_release(void *handle) {
    CFBridgingRelease(handle);
}

int orbit_draw(void *handle, uint8_t *pixels, size_t width, size_t height,
               const float *params, int distant) {
    @autoreleasepool {
        OrbitGPU *gpu = (__bridge OrbitGPU *)handle;
        size_t bytes = 3 * width * height;
        if (gpu->output.length < bytes) {
            gpu->output = [gpu->queue.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        }
        if (!gpu->output) return 0;
        id<MTLCommandBuffer> commands = [gpu->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        if (!encoder) return 0;
        [encoder setComputePipelineState:gpu->pipeline];
        [encoder setBuffer:(distant ? gpu->distant : gpu->full) offset:0 atIndex:0];
        [encoder setBuffer:gpu->output offset:0 atIndex:1];
        [encoder setBytes:params length:8*sizeof(float) atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) return 0;
        memcpy(pixels, gpu->output.contents, bytes);
        return 1;
    }
}
