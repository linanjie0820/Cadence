#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

namespace py = pybind11;

class FrozenExpertGroup {
    std::vector<at::Tensor> weights;
    std::vector<at::Tensor> transposed;

public:
    explicit FrozenExpertGroup(std::vector<at::Tensor> frozen) : weights(std::move(frozen)) {
        TORCH_CHECK(!weights.empty(), "No expert weights");
        for (const auto& w : weights) {
            TORCH_CHECK(w.is_cuda() && !w.requires_grad() && w.is_contiguous() &&
                        w.scalar_type() == at::kBFloat16 && w.dim() == 2 &&
                        w.sizes() == weights.front().sizes() && w.device() == weights.front().device(),
                        "Frozen expert matrices must be contiguous BF16 weights of the same shape");
            transposed.push_back(w.t());
        }
    }

    at::Tensor project(at::Tensor x, const std::vector<int64_t>& ends, bool backward) const {
        const auto& mats = backward ? weights : transposed;
        TORCH_CHECK(x.dim() == 2 && x.size(1) == mats.front().size(0) &&
                    x.scalar_type() == at::kBFloat16 && x.device() == weights.front().device(),
                    "Invalid expert projection input");
        TORCH_CHECK(ends.size() == mats.size() && ends.back() == x.size(0),
                    "Expert splits must cover every routed row");
        auto out = at::empty({x.size(0), mats.front().size(1)}, x.options());
        int64_t start = 0;
        for (size_t i = 0; i < ends.size(); ++i) {
            const auto count = ends[i] - start;
            TORCH_CHECK(count >= 0, "Expert splits are not sorted");
            if (count > 0) {
                auto dst = out.narrow(0, start, count);
                at::mm_out(dst, x.narrow(0, start, count), mats[i]);
            }
            start = ends[i];
        }
        return out;
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<FrozenExpertGroup>(m, "FrozenExpertGroup")
        .def(py::init<std::vector<at::Tensor>>())
        .def("project", &FrozenExpertGroup::project, py::call_guard<py::gil_scoped_release>());
}
