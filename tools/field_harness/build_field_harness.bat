@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 >nul
set SRC=%~dp0..\..
set CORE=%SRC%\source\src\core
nvcc -O3 -arch=sm_120 -std=c++17 --allow-unsupported-compiler -Xcompiler="/W3,/EHsc" ^
  -I %SRC%\source\external\VkFFT\vkFFT ^
  -I %SRC%\common\color ^
  -o %~dp0field_harness.exe ^
  %~dp0field_harness.cu ^
  %SRC%\source\src\cuda\LensDiffCuda.cu ^
  %SRC%\source\src\cuda\LensDiffCudaVkFFT.cu ^
  %CORE%\LensDiffApertureImage.cpp ^
  %CORE%\LensDiffCpuReference.cpp ^
  %CORE%\LensDiffFileDialog.cpp ^
  %CORE%\LensDiffPhase.cpp ^
  %CORE%\LensDiffSpectrum.cpp ^
  %CORE%\LensDiffTransfer.cpp ^
  %SRC%\common\color\ColorManagement.cpp ^
  -lcufft -lnvrtc -lcuda -lwindowscodecs -lcomdlg32 -lole32
