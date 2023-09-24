#!/bin/sh
# Environment
export LD_LIBRARY_PATH=/home/niukeke/work/doc/mws1225-ocl-so/mws1225-ocl-so/:$LD_LIBRARY_PATH

echo "im2col half"
../../build/clblast_client_xim2col -channels 64 -height 64 -width 64 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 16
../../build/clblast_client_xim2col -channels 64 -height 128 -width 128 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 16
../../build/clblast_client_xim2col -channels 64 -height 256 -width 256 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 16
../../build/clblast_client_xim2col -channels 64 -height 512 -width 512 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 16
../../build/clblast_client_xim2col -channels 64 -height 640 -width 640 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 16
../../build/clblast_client_xim2col -channels 64 -height 768 -width 768 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 16
../../build/clblast_client_xim2col -channels 64 -height 1024 -width 1024 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 16
echo "im2col float"
../../build/clblast_client_xim2col -channels 64 -height 64 -width 64 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 32
../../build/clblast_client_xim2col -channels 64 -height 128 -width 128 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 32
../../build/clblast_client_xim2col -channels 64 -height 256 -width 256 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 32
../../build/clblast_client_xim2col -channels 64 -height 512 -width 512 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 32
../../build/clblast_client_xim2col -channels 64 -height 640 -width 640 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 32
../../build/clblast_client_xim2col -channels 64 -height 768 -width 768 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 32
../../build/clblast_client_xim2col -channels 64 -height 1024 -width 1024 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 32
echo "im2col float complex"
../../build/clblast_client_xim2col -channels 64 -height 64 -width 64 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 3232
../../build/clblast_client_xim2col -channels 64 -height 128 -width 128 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 3232
../../build/clblast_client_xim2col -channels 64 -height 256 -width 256 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 3232
../../build/clblast_client_xim2col -channels 64 -height 512 -width 512 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 3232
../../build/clblast_client_xim2col -channels 64 -height 640 -width 640 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 3232
../../build/clblast_client_xim2col -channels 64 -height 768 -width 768 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 3232
../../build/clblast_client_xim2col -channels 64 -height 1024 -width 1024 -kernelh 3 -kernelw 3 -padh 0 -padw 0 -strideh 1 -stridew 1 -dilationh 1 -dilationw 1 -precision 3232