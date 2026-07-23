# Memory Hierarchy and Data Flow

> Ascend NPU Memory Architecture for Tensor API Programming
> Source: `impl/tensor_api/`, `include/tensor_api/`

---

## 1. Memory Locations

### 1.1 Physical Memory Types

| Location | Qualifier | Description | Typical Size | Usage |
|----------|-----------|-------------|--------------|-------|
| **GM** | `__gm__` | Global Memory (HBM) | GB range | Host-visible, kernel I/O |
| **UB** | `__ubuf__` | Unified Buffer (L2) | 192 KB | Vector compute, UB→GM output |
| **L1** | `__cbuf__` | L1 Cache Buffer | 256 KB | Cube data staging, UB↔L1 |
| **L0A** | `__ca__` | L0 Matrix A | 64 KB | Cube input A (NZ layout) |
| **L0B** | `__cb__` | L0 Matrix B | 64 KB | Cube input B (ZN layout) |
| **L0C** | `__cc__` | L0 Matrix C (accumulator) | 64 KB | Cube output C |
| **BiasBuf** | `__biasbuf__` | Bias Buffer | — | Cube bias input |
| **FixBuf** | `__fixbuf__` | Fixpipe Buffer | — | L0C→GM fixpipe staging |
| **SSBUF** | `__aibuf__` | AI Buffer | — | AI-specific staging |

### 1.2 Location Tags

```cpp
namespace Location {
    struct GM;   // Global Memory
    struct UB;   // Unified Buffer
    struct L1;   // L1 Cache Buffer (cbuf)
    struct L0A;  // L0 Matrix A (ca)
    struct L0B;  // L0 Matrix B (cb)
    struct L0C;  // L0 Matrix C (cc)
}
```

Used with `MakeMemPtr<Location::GM>(ptr)` to explicitly tag pointer location.

### 1.3 Qualifier to Location Mapping

| Qualifier | Location Tag | Memory Type |
|-----------|-------------|-------------|
| `__gm__` | `Location::GM` | Global Memory (HBM) |
| `__ubuf__` | `Location::UB` | Unified Buffer |
| `__cbuf__` | `Location::L1` | L1 Cache Buffer |
| `__ca__` | `Location::L0A` | L0 Matrix A |
| `__cb__` | `Location::L0B` | L0 Matrix B |
| `__cc__` | `Location::L0C` | L0 Matrix C |
| `__biasbuf__` | (special) | Bias Buffer |
| `__fixbuf__` | (special) | Fixpipe Buffer |

---

## 2. Data Flow Paths

### 2.1 Cube Compute Pipeline

```
                    ┌─────────────┐
                    │     GM      │ (HBM, GB)
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
              ▼            ▼            ▼
        ┌─────────┐  ┌─────────┐  ┌─────────┐
        │   L1    │  │   L1    │  │   L1    │  (256 KB cbuf)
        │  (A)    │  │  (B)    │  │ (Bias)  │
        └────┬────┘  └────┬────┘  └────┬────┘
             │            │            │
             ▼            ▼            ▼
        ┌─────────┐  ┌─────────┐  ┌─────────┐
        │   L0A   │  │   L0B   │  │ BiasBuf │  (64 KB each)
        │  (ca)   │  │  (cb)   │  │         │
        └────┬────┘  └────┬────┘  └────┬────┘
             │            │            │
             └──────┬─────┘            │
                    │                  │
                    ▼                  │
             ┌──────────────┐          │
             │   MmadUnit   │◄─────────┘
             │  (Cube ALU)  │
             └──────┬───────┘
                    │
                    ▼
             ┌──────────────┐
             │     L0C      │  (64 KB cc)
             │  (accum)     │
             └──────┬───────┘
                    │
                    ▼
             ┌──────────────┐
             │    FixBuf    │  (optional staging)
             └──────┬───────┘
                    │
                    ▼
             ┌──────────────┐
             │     GM/UB    │
             └──────────────┘
```

### 2.2 Copy Operations by Path

| Source | Destination | CopyAtom | Arch Implementation |
|--------|-------------|----------|---------------------|
| GM | L1 | `CopyGM2L1` | `arch/cube/gm_to_l1/` |
| L1 | L0A | `CopyL12L0A` | `arch/cube/l1_to_l0a/` |
| L1 | L0B | `CopyL12L0B` | `arch/cube/l1_to_l0b/` |
| L1 | BiasBuf | `CopyL12BT` | `arch/cube/l1_to_bt/` |
| L1 | FixBuf | `CopyL12FB` | `arch/cube/l1_to_fb/` |
| L1 | L0 ScaleA | `CopyL12L0ScaleA` | `arch/cube/l1_to_l0scalea/` |
| L1 | L0 ScaleB | `CopyL12L0ScaleB` | `arch/cube/l1_to_l0scaleb/` |
| L1 | UB | `CopyL12UB` | `arch/cube/l1_to_ub/` |
| L0C | GM | `CopyL0C2GM` | `arch/cube/l0c_to_gm/` (fixpipe) |
| L0C | UB | `CopyL0C2UB` | `arch/cube/l0c_to_ub/` |
| GM | UB | `CopyGM2UB` | `arch/vector/gm_to_ub/` |
| UB | GM | `CopyUB2GM` | `arch/vector/ub_to_gm/` |
| UB | L1 | `CopyUB2L1` | `arch/vector/ub_to_l1/` |

### 2.3 Vector Pipeline

```
        ┌─────────┐
        │   GM    │
        └────┬────┘
             │ (CopyGM2UB)
             ▼
        ┌─────────┐
        │   UB    │  (192 KB)
        └────┬────┘
             │ (Vector compute)
             ▼
        ┌─────────┐
        │   UB    │
        └────┬────┘
             │ (CopyUB2GM)
             ▼
        ┌─────────┐
        │   GM    │
        └─────────┘
```

---

## 3. Layout Format Conversions

### 3.1 Supported Conversions (GM → L1)

The `CopyGM2L1` operation automatically handles layout format conversion:

| Source Format | Destination Format | Pattern |
|---------------|-------------------|---------|
| NDExt | NDExt | ND→ND (continuous or padded) |
| NDExt | NZ | ND→NZ (most common for Cube) |
| NDExt | ZN | ND→ZN |
| NDExt | ZZ | ND→ZZ |
| NDExt | NN | ND→NN |
| DNExt | NZ | DN→NZ |
| DNExt | ZN | DN→ZN |
| DNExt | ZZ | DN→ZZ |
| DNExt | NN | DN→NN |
| ND | ND | ND→ND (flat) |
| DN | DN | DN→DN (flat) |
| NZ | NZ | NZ→NZ (same format) |
| ZN | ZN | ZN→ZN (same format) |

### 3.2 ND to NZ Conversion Details

ND (row-major) to NZ (16×16 block) conversion:

```
ND Layout: (M, N) stride (N, 1)
  → NZ Layout: ((16, M/16), (C0, N/C0)) stride ((C0, C0*16), (1, C0*align(M,16)))

Where C0 = 32 / sizeof(T)
  half (2B)  → C0 = 16
  float (4B) → C0 = 8
  int8 (1B)  → C0 = 32
  fp4 (0.5B) → C0 = 64
```

### 3.3 DN to NZ Conversion Details

DN (column-major) to NZ conversion:

```
DN Layout: (M, N) stride (1, M)
  → NZ Layout: ((16, M/16), (C0, N/C0)) stride ((C0, C0*16), (1, C0*align(M,16)))
```

The hardware MTE2 engine performs this conversion automatically during GM→L1 transfer.

---

## 4. DataCopyPad for Non-Aligned Access

### 4.1 Pad Configuration

When source data is not aligned to C0 boundaries, padding is needed:

```cpp
// Set pad value for unaligned copies
SetPadValue(padValue);

// DataCopyPad for non-aligned access
DataCopyPad(dstTensor, srcTensor, {rightPad, leftPad});
```

### 4.2 Alignment Requirements

| Memory | Alignment | Notes |
|--------|-----------|-------|
| GM → L1 (aligned) | 32 bytes | C0-aligned data |
| GM → L1 (non-aligned) | Variable | Uses pad configuration |
| L1 → L0 | C0 elements | Must be C0-aligned |
| L0C → GM | 32 bytes | Fixpipe output |

---

## 5. CacheMode

### 5.1 Cache Mode Options

```cpp
enum class CacheMode : uint8_t {
    CACHE_MODE_NORMAL = 0,      // Default L2 caching
    CACHE_MODE_DISABLE = 4,     // No caching (streaming access)
    CACHE_MODE_LAST,            // Last access hint (evict after use)
    CACHE_MODE_PERSISTENT       // Persistent data (keep in cache)
};
```

### 5.2 Usage

```cpp
// Set cache mode on GlobalTensor
auto gmTensor = MakeTensor(gmPtr, layout);
gmTensor.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);

// Cache mode is stored in ViewEngine
// Affects L2 cache behavior for GM→UB/GM→L1 transfers
```

### 5.3 When to Use Each Mode

| Mode | Use Case |
|------|----------|
| `NORMAL` | Default, general-purpose |
| `DISABLE` | Streaming data, no reuse |
| `LAST` | Data won't be needed again |
| `PERSISTENT` | Data reused across iterations |

---

## 6. Memory Buffer Allocation

### 6.1 Buffer Declarations

```cpp
// GM buffers (kernel parameters)
__gm__ half* gmA;   // Input A in GM
__gm__ half* gmB;   // Input B in GM
__gm__ float* gmC;  // Output C in GM

// UB buffers (local)
__ubuf__ half ubBuf[SIZE];   // Unified Buffer

// L1 buffers (Cube staging)
__cbuf__ half l1ABuf[SIZE];  // L1 for matrix A
__cbuf__ half l1BBuf[SIZE];  // L1 for matrix B

// L0 buffers (Cube registers)
__ca__ half l0ABuf[SIZE];    // L0A
__cb__ half l0BBuf[SIZE];    // L0B
__cc__ float l0CBuf[SIZE];   // L0C

// Bias buffer
__biasbuf__ float biasBuf[SIZE];  // Bias storage
```

### 6.2 Buffer Size Calculations

```
L1 buffer size = BASE_M * BASE_K * sizeof(T)  // for matrix A
              or BASE_K * BASE_N * sizeof(T)  // for matrix B

L0A buffer size = BASE_M * BASE_K * sizeof(T)
L0B buffer size = BASE_K * BASE_N * sizeof(T)
L0C buffer size = BASE_M * BASE_N * sizeof(output_T)

UB buffer size = depends on vector operation
```

### 6.3 Memory Constraints

| Buffer | Max Size | Typical Tile |
|--------|----------|--------------|
| L1 | 256 KB | 128×128 × 2B = 32 KB |
| L0A | 64 KB | 128×64 × 2B = 16 KB |
| L0B | 64 KB | 64×128 × 2B = 16 KB |
| L0C | 64 KB | 128×128 × 4B = 64 KB |
| UB | 192 KB | Depends on operation |

---

## 7. Data Flow in Matmul Example

```
Step 1: GM → L1
  Copy(copyGM2L1, l1ATensor, gmATensor.Slice(...))
  Copy(copyGM2L1, l1BTensor, gmBTensor.Slice(...))

Step 2: L1 → L0
  Copy(copyL12L0A, l0ATensor, l1ATensor.Slice(...))
  Copy(copyL12L0B, l0BTensor, l1BTensor.Slice(...))

Step 3: MMAD
  Mmad(mmadAtom, l0CTensor, l0ATensor, l0BTensor)

Step 4: L0C → GM
  Copy(copyL0C2GM, gmCTensor.Slice(...), l0CTensor)
```

### 7.1 Pipeline Stages

```
MTE2 (GM→L1):  [A_tile] [B_tile]
MTE1 (L1→L0):           [A_L0] [B_L0]
Cube (MMAD):                      [Mmad]
FIX (L0C→GM):                            [C_out]
```

Use `Mutex::Lock/Unlock` and `PipeBarrier` to synchronize stages.

---

## 8. Quantization Data Flow

For quantized operations (e.g., INT8 with scale):

```
GM (INT8) → L1 (INT8) → L0A (INT8)
GM (Scale) → L1 (Scale) → L0 ScaleA (FP32)

MMAD: L0A (INT8) × L0B (INT8) + Scale
  → L0C (FP32)
```

CopyL12L0ScaleA/CopyL12L0ScaleB handle scale data movement.
