# Third-party attribution

- The standard solver follows the public [pypibt reference](https://github.com/Kei18/pypibt/tree/a3c97f60413c6619a29a5022969896bc54877edc), copyright 2023 Keisuke Okumura, [MIT license](https://github.com/Kei18/pypibt/blob/a3c97f60413c6619a29a5022969896bc54877edc/LICENCE.txt).
- The CUDA random generator reproduces the PCG64 XSL-RR stream and 32-bit buffering used by NumPy. See the [PCG64 copyright and license](https://github.com/numpy/numpy/blob/v2.4.2/numpy/random/src/pcg64/pcg64.h) and the [NumPy license](https://github.com/numpy/numpy/blob/v2.4.2/LICENSE.txt).
- The public comparison downloads its map and scenario via the pinned reference checkout. The data is from the [Moving AI MAPF benchmarks](https://www.movingai.com/benchmarks/mapf.html), available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/).

## CUDA binaries

The binary distributions include the NVIDIA CUDA runtime supplied under the [CUDA Toolkit license](https://docs.nvidia.com/cuda/archive/12.4.1/eula/index.html) and use CUB device radix sort. The following notice accompanies CUB.

```text
Copyright (c) 2011, Duane Merrill.  All rights reserved.
Copyright (c) 2011-2023, NVIDIA CORPORATION.  All rights reserved.
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    * Neither the name of the NVIDIA CORPORATION nor the
      names of its contributors may be used to endorse or promote products
      derived from this software without specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL NVIDIA CORPORATION BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
