#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

// Keep the activations in FP16 across the Python boundary. Core ML's Python
// predict() converts these inputs and outputs to float32.
static MLMultiArray *activation(void *data, int tokens, NSError **error) {
    return [[MLMultiArray alloc] initWithDataPointer:data
        shape:@[@1, @768, @1, @(tokens)]
        dataType:MLMultiArrayDataTypeFloat16
        strides:@[@(768 * tokens), @(tokens), @(tokens), @1]
        deallocator:nil error:error];
}

static void report(char *dest, size_t size, NSString *message) {
    snprintf(dest, size, "%s", message.UTF8String);
}

void *open_mlp(const char *path, int tokens, char *error, size_t size) {
    @autoreleasepool {
        MLModelConfiguration *config = [MLModelConfiguration new];
        config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        NSError *err = nil;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        MLModel *model = [MLModel modelWithContentsOfURL:url configuration:config error:&err];
        if (!model) {
            report(error, size, err.localizedDescription);
            return NULL;
        }
        MLModelDescription *desc = model.modelDescription;
        NSArray *expected = @[@1, @768, @1, @(tokens)];
        MLMultiArrayConstraint *x = desc.inputDescriptionsByName[@"x"].multiArrayConstraint;
        MLMultiArrayConstraint *y = desc.outputDescriptionsByName[@"y"].multiArrayConstraint;
        if (![x.shape isEqualToArray:expected] || ![y.shape isEqualToArray:expected] ||
            x.dataType != MLMultiArrayDataTypeFloat16 || y.dataType != MLMultiArrayDataTypeFloat16) {
            report(error, size, @"Unexpected Core ML input or output");
            return NULL;
        }
        return (__bridge_retained void *)model;
    }
}

void close_mlp(void *ptr) {
    CFBridgingRelease(ptr);
}

int run_mlp(void *ptr, uint16_t *input, uint16_t *output, int batch, int tokens,
            char *error, size_t size) {
    MLModel *model = (__bridge MLModel *)ptr;
    for (int i = 0; i < batch; i++) {
        @autoreleasepool {
            NSError *err = nil;
            size_t offset = (size_t)i * tokens * 768;
            MLMultiArray *x = activation(input + offset, tokens, &err);
            MLMultiArray *y = activation(output + offset, tokens, &err);
            if (!x || !y) {
                report(error, size, err.localizedDescription);
                return 0;
            }
            MLDictionaryFeatureProvider *features = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{@"x":x} error:&err];
            MLPredictionOptions *options = [MLPredictionOptions new];
            options.outputBackings = @{@"y":y};
            id<MLFeatureProvider> result = features ?
                [model predictionFromFeatures:features options:options error:&err] : nil;
            if (!result) {
                report(error, size, err.localizedDescription);
                return 0;
            }
            if ([result featureValueForName:@"y"].multiArrayValue.dataPointer != output + offset) {
                report(error, size, @"Core ML did not use the requested output buffer");
                return 0;
            }
        }
    }
    return 1;
}
