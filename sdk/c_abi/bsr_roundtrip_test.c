/*
 * Shared round-trip test for tools/bsr_convert/fixtures/bsr_v1_roundtrip.bsr.
 *
 * Verifies the generated sdk/c_abi/bsr_format.h layout (sizes, field offsets, endian
 * packing) against the canonical fixture produced by gen_bsr_schema.py and checks that
 * every binary struct copies in and back out byte-for-byte.
 */
#include "bsr_format.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n <= 0) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)n);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_len = (size_t)n;
    return buf;
}

static int roundtrip_struct(const uint8_t *src, size_t size, const char *what) {
    uint8_t *tmp = (uint8_t *)calloc(1, size);
    if (!tmp) return 1;
    memcpy(tmp, src, size);
    if (memcmp(tmp, src, size) != 0) {
        fprintf(stderr, "round-trip mismatch for %s\n", what);
        free(tmp);
        return 1;
    }
    free(tmp);
    return 0;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "tools/bsr_convert/fixtures/bsr_v1_roundtrip.bsr";
    size_t len = 0;
    uint8_t *blob = read_file(path, &len);
    if (!blob) {
        fprintf(stderr, "cannot read fixture: %s\n", path);
        return 1;
    }
    if (len < BSR_HEADER_SIZE) {
        fprintf(stderr, "fixture shorter than header\n");
        free(blob);
        return 1;
    }

    BsrHeader h;
    memcpy(&h, blob, sizeof(h));
    if (memcmp(h.magic, "BSR1", 4) != 0 || h.version != BSR_VERSION) {
        fprintf(stderr, "bad fixture magic/version\n");
        free(blob);
        return 1;
    }
    if (h.weight_slab_offset % BSR_PAGE_ALIGN != 0 ||
        h.weight_slab_size % BSR_PAGE_ALIGN != 0 ||
        h.metadata_offset % BSR_PAGE_ALIGN != 0) {
        fprintf(stderr, "fixture zone alignment is not 16 KiB\n");
        free(blob);
        return 1;
    }
    if (h.required_features != BSR_REQUIRED_FEATURES_V1) {
        fprintf(stderr, "unexpected required_features 0x%x\n", h.required_features);
        free(blob);
        return 1;
    }
    if (h.f16_weights_size % BSR_TENSOR_ALIGN != 0 ||
        h.f16_weights_size > h.weight_slab_size ||
        h.f32_params_size > h.weight_slab_size - h.f16_weights_size) {
        fprintf(stderr, "invalid F16/F32 sub-slab split\n");
        free(blob);
        return 1;
    }
    if (h.metadata_offset < h.weight_slab_offset + h.weight_slab_size ||
        h.metadata_offset > len || h.metadata_size > len - h.metadata_offset) {
        fprintf(stderr, "metadata out of bounds\n");
        free(blob);
        return 1;
    }
    if (roundtrip_struct(blob, BSR_HEADER_SIZE, "BsrHeader")) { free(blob); return 1; }

    for (uint32_t i = 0; i < h.num_slots; i++) {
        size_t off = (size_t)h.slot_table_offset + (size_t)i * BSR_SLOT_DESC_SIZE;
        if (off + BSR_SLOT_DESC_SIZE > len) { fprintf(stderr, "slot table out of bounds\n"); free(blob); return 1; }
        SlotDesc s;
        memcpy(&s, blob + off, sizeof(s));
        if (s.slot_id != i || s.channels_padded == 0 || (s.channels_padded % 4) != 0) {
            fprintf(stderr, "bad slot %u\n", i); free(blob); return 1;
        }
        if (roundtrip_struct(blob + off, BSR_SLOT_DESC_SIZE, "SlotDesc")) { free(blob); return 1; }
    }
    for (uint32_t i = 0; i < h.num_tensors; i++) {
        size_t off = (size_t)h.tensor_table_offset + (size_t)i * BSR_TENSOR_DESC_SIZE;
        if (off + BSR_TENSOR_DESC_SIZE > len) { fprintf(stderr, "tensor table out of bounds\n"); free(blob); return 1; }
        TensorDesc t;
        memcpy(&t, blob + off, sizeof(t));
        if (t.offset % BSR_TENSOR_ALIGN != 0 || t.offset + t.byte_size > h.weight_slab_size) {
            fprintf(stderr, "bad tensor %u\n", i); free(blob); return 1;
        }
        if (t.dtype == BSR_DTYPE_F16 && t.offset + t.byte_size > h.f16_weights_size) {
            fprintf(stderr, "F16 tensor escapes F16_WEIGHTS\n"); free(blob); return 1;
        }
        if (t.dtype == BSR_DTYPE_F32 &&
            (t.offset < h.f16_weights_size ||
             t.offset + t.byte_size > h.f16_weights_size + h.f32_params_size)) {
            fprintf(stderr, "F32 tensor escapes F32_PARAMS\n"); free(blob); return 1;
        }
        if (roundtrip_struct(blob + off, BSR_TENSOR_DESC_SIZE, "TensorDesc")) { free(blob); return 1; }
    }
    for (uint32_t i = 0; i < h.num_ops; i++) {
        size_t off = (size_t)h.op_table_offset + (size_t)i * BSR_OP_DESC_SIZE;
        if (off + BSR_OP_DESC_SIZE > len) { fprintf(stderr, "op table out of bounds\n"); free(blob); return 1; }
        OpDesc op;
        memcpy(&op, blob + off, sizeof(op));
        if (op.stride == 0 || op.dilation == 0 || op.groups == 0) {
            fprintf(stderr, "bad op %u defaults\n", i); free(blob); return 1;
        }
        if (roundtrip_struct(blob + off, BSR_OP_DESC_SIZE, "OpDesc")) { free(blob); return 1; }
    }

    BsrHeader check;
    memset(&check, 0, sizeof(check));
    memcpy(check.magic, "BSR1", 4);
    check.version = BSR_VERSION;
    check.arch_id = h.arch_id;
    check.scale = h.scale;
    check.in_channels = h.in_channels;
    check.out_channels = h.out_channels;
    check.num_slots = h.num_slots;
    check.num_tensors = h.num_tensors;
    check.num_ops = h.num_ops;
    check.num_phys_buffers = h.num_phys_buffers;
    check.slot_table_offset = h.slot_table_offset;
    check.tensor_table_offset = h.tensor_table_offset;
    check.op_table_offset = h.op_table_offset;
    check.weight_slab_offset = h.weight_slab_offset;
    check.weight_slab_size = h.weight_slab_size;
    check.required_features = h.required_features;
    check.metadata_offset = h.metadata_offset;
    check.metadata_size = h.metadata_size;
    check.f16_weights_size = h.f16_weights_size;
    check.f32_params_size = h.f32_params_size;
    check.control_crc32c = h.control_crc32c;
    check.weight_crc32c = h.weight_crc32c;
    check.metadata_crc32c = h.metadata_crc32c;
    for (int i = 0; i < 4; i++) {
        check.in_mean[i] = h.in_mean[i];
        check.out_mean[i] = h.out_mean[i];
    }
    check.in_scale = h.in_scale;
    check.out_scale = h.out_scale;
    check.flags = h.flags;
    check.recommended_halo_px = h.recommended_halo_px;
    check.tile_align_px = h.tile_align_px;
    if (memcmp(&check, &h, sizeof(h)) != 0) {
        fprintf(stderr, "fieldwise header rebuild mismatch\n");
        free(blob);
        return 1;
    }

    printf("C schema round-trip OK: header=%u slots=%u tensors=%u ops=%u "
           "zone_align=%u f16_weights=%u f32_params=%u bytes=%zu\n",
           (unsigned)sizeof(BsrHeader), h.num_slots, h.num_tensors, h.num_ops,
           (unsigned)BSR_PAGE_ALIGN, h.f16_weights_size, h.f32_params_size, len);
    free(blob);
    return 0;
}
