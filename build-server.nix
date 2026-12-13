# Profiling build of llama-server from the fork, using the fork's own Nix expression
# (the same path the NixOS llama-swap package uses) plus the README's profiling flags:
#   -DMOE_NVTX (compiled in; off unless MOE_NVTX=1 at run time), -g, -fno-omit-frame-pointer.
# Invoke via build-server.sh; not meant to be built standalone.
{
  pkgsSrc,
  src ? /home/melody/Projects/ruby-llamacppfork,
  cudaCapabilities ? [ "12.0" ], # = sm_120, the RTX 5070 Ti (same as the deployed build)
}:
let
  pkgs = import pkgsSrc {
    config = {
      allowUnfree = true;
      cudaSupport = true;
      inherit cudaCapabilities;
    };
  };
  lib = pkgs.lib;
  forkSrc = builtins.path {
    path = src;
    name = "llama-cpp-ruby";
    # the symlink we install into <fork>/build/bin is our own output; keep it out
    # of the source hash (and out of the sandbox build dir)
    filter =
      path: type:
      let
        p = toString path;
      in
      !(
        lib.hasPrefix "build/" p
        || p == "build"
        || lib.hasPrefix "${toString src}/build/" p
        || p == "${toString src}/build"
      );
  };
  scope = pkgs.callPackage "${forkSrc}/.devops/nix/scope.nix" { llamaVersion = "0-prof"; };
  base = scope.llama-cpp.override { useCuda = true; };
  nvtx = pkgs.cudaPackages.nvtx;
  prof = base.overrideAttrs (old: {
    # CMake picks these env vars up at configure time (this cc-wrapper was verified
    # NOT to honor NIX_CFLAGS_COMPILE at build time, 2026-12-12)
    CFLAGS = "-DMOE_NVTX -I${nvtx.include}/include -g -fno-omit-frame-pointer";
    CXXFLAGS = "-DMOE_NVTX -I${nvtx.include}/include -g -fno-omit-frame-pointer";
    # keep the debug sections (perf's call-graph symbolization needs them; stdenv
    # strips by default and the store has no /usr/lib/debug for perf to fall back on)
    dontStrip = true;
    # nvcc reads this env var natively (device pass too); ggml-cuda.cu uses MOE_NVTX
    NVCC_PREPEND_FLAGS = "-DMOE_NVTX -I${nvtx.include}/include -g -lineinfo";
    cmakeFlags = (old.cmakeFlags or [ ]) ++ [
      # CPU ISA flags, same list as the NIXOS llama-swap module: in the Nix sandbox ggml
      # turns its default ISA detection off (SOURCE_DATE_EPOCH), so all are set explicitly.
      # i7-14700K: AVX2 + AVX-VNNI, no AVX-512.
      (lib.cmakeBool "GGML_SSE42" true)
      (lib.cmakeBool "GGML_AVX" true)
      (lib.cmakeBool "GGML_AVX2" true)
      (lib.cmakeBool "GGML_FMA" true)
      (lib.cmakeBool "GGML_F16C" true)
      (lib.cmakeBool "GGML_BMI2" true)
      (lib.cmakeBool "GGML_AVX_VNNI" true)
    ];
  });
in
prof
