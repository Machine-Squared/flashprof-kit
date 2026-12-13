{ pkgsSrc }:
# membw (DRAM bw) + gpubw (VRAM/PCIe bw), the ceiling tools from the README.
# Built through Nix so nvcc gets the proper nixpkgs CUDA environment (manual nvcc on NixOS
# can't find its own headers). sm_120 = RTX 5070 Ti, matching the server build's cudaCapabilities.
let
  pkgs = import pkgsSrc {
    config = {
      allowUnfree = true;
      cudaSupport = true;
    };
  };
in
pkgs.stdenv.mkDerivation {
  name = "flashprof-ceiling-tools";
  src = ./.;
  nativeBuildInputs = [ pkgs.cudaPackages.cuda_nvcc ];
  buildInputs = [
    pkgs.cudaPackages.backendStdenv.cc.cc.lib
    pkgs.cudaPackages.cuda_cudart
  ];
  buildPhase = ''
    runHook preBuild
    ${pkgs.stdenv.cc.targetPrefix}gcc -O3 -march=native -pthread -o membw membw.c
    nvcc -O3 -arch=sm_120 -std=c++17 -o gpubw gpubw.cu
    runHook postBuild
  '';
  installPhase = ''
    runHook preInstall
    mkdir -p $out/bin
    install -m755 membw gpubw $out/bin
    runHook postInstall
  '';
}
