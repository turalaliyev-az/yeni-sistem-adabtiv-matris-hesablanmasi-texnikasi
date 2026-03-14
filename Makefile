# ==================== Makefile ====================
# Build: make
# Clean: make clean
# Run:   make run

CXX      := g++
NVCC     := nvcc
ARCH     := sm_80

CXXFLAGS := -O3 -mavx2 -mfma -fopenmp -std=c++17
NVCCFLAGS := -arch=$(ARCH) -std=c++17 -Xcompiler "-fopenmp"

TARGET   := yeni
CUDA_OBJ := yeni.o
CPU_OBJ  := cpu_engine.o

all: $(TARGET)

# 1. Compile CPU-only AVX-512 code with g++ (NO nvcc, NO amxtileintrin.h issue)
$(CPU_OBJ): cpu_engine.cpp bsr_engine.h
	$(CXX) $(CXXFLAGS) -c cpu_engine.cpp -o $(CPU_OBJ)

# 2. Compile CUDA code with nvcc (NO immintrin.h, NO AVX-512 intrinsics)
$(CUDA_OBJ): yeni.cu bsr_engine.h
	$(NVCC) $(NVCCFLAGS) -c yeni.cu -o $(CUDA_OBJ)

# 3. Link both object files with nvcc (handles cudart etc.)
$(TARGET): $(CUDA_OBJ) $(CPU_OBJ)
	$(NVCC) $(NVCCFLAGS) $(CUDA_OBJ) $(CPU_OBJ) -o $(TARGET) -lgomp

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) $(CUDA_OBJ) $(CPU_OBJ)

.PHONY: all run clean
