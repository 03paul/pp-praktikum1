#include "RefBridge.h"
#include <iomanip>
#include <iostream>

int main() {
    using namespace dnntest;
    std::cout << std::setprecision(17);
    for (int samples : {1, 2, 3, 5}) {
        for (std::size_t batch : {1u, 2u, 3u, 10u}) {
            NetworkSpec spec;
            PretrainedLayer layer;
            layer.weights = {{1.0}};
            layer.bias = {0.0};
            layer.activation.kind = ActKind::TestTanh;
            spec.pretrained = {layer};
            spec.loss = LossKind::TestSquaredError;
            Mat inputs(samples, Vec{1.0});
            Mat outputs(samples, Vec{0.0});
            const auto trace = dnnref::runNetwork(spec,
                {NetworkOp::trainBatch(inputs, outputs, batch, 1, 0.1)},
                feature::NetworkTrainBatch);
            const auto& s = trace.back();
            const auto& l = s.layers[0];
            std::cout << "samples=" << samples << " batch=" << batch
                      << " error=" << toString(s.error)
                      << " w=" << l.weights[0][0] << " b=" << l.bias[0]
                      << " z=" << l.preActivationOutput[0]
                      << " dw=" << l.dWeights[0][0]
                      << " count=" << l.numProcessedSamples
                      << " cost=" << s.costHistory[0]
                      << " output=" << s.output[0] << '\n';
        }
    }
}
