"""Build the two official AutoAWQ CUDA operations used by this inference checkpoint."""

import argparse
import hashlib
from pathlib import Path

import requests
from torch.utils.cpp_extension import load

REVISION = 'c7b0e88c327694c715b0a758d9ce8fd414a1fa21'
SOURCE = f'https://raw.githubusercontent.com/casper-hansen/AutoAWQ_kernels/{REVISION}/awq_ext/quantization'
DIGESTS = {
    'gemm_cuda_gen.cu': '974980f34d7269c9a33ccd642d9dc9bc8700f58e9afc63d65634dedd9c5fc5a6',
    'gemm_cuda.h': '2e962fb644d131795cf2f9f96c5b45c693b7a6962426fb993809cc3fd47bc187',
    'dequantize.cuh': '2fe8d23482c5c6ca1cf3d42497a6dfd5d3cf13a5c4ff573e257d5b4f2a664911',
}
BINDINGS = '''#include <torch/extension.h>
#include "gemm_cuda.h"
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("gemm_forward_cuda", &gemm_forward_cuda);
    m.def("dequantize_weights_cuda", &dequantize_weights_cuda);
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('/tmp/nutri_twostep_awq_build'))
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name, expected in DIGESTS.items():
        dest = out / name
        if not dest.exists():
            response = requests.get(f'{SOURCE}/{name}',timeout=45)
            response.raise_for_status()
            contents = response.content
        else:
            contents = dest.read_bytes()
        if hashlib.sha256(contents).hexdigest() != expected:
            raise ValueError('Official source checksum differs for '+name)
        if not dest.exists():
            dest.write_bytes(contents)
    bindings = out / 'bind.cpp'
    bindings.write_text(BINDINGS)
    load(name='awq_ext', sources=[str(bindings),str(out/'gemm_cuda_gen.cu')],extra_include_paths=[str(out)],
         extra_cflags=['-O2'],extra_cuda_cflags=['-O3','--use_fast_math','-U__CUDA_NO_HALF_OPERATORS__',
         '-U__CUDA_NO_HALF_CONVERSIONS__','--expt-relaxed-constexpr','--expt-extended-lambda'],
         build_directory=str(out),verbose=True)


if __name__ == '__main__':
    main()
