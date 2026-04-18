// Compile: gcc -O3 -msse2 -pthread -lm -o sieve_best sieve_best.c
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <inttypes.h>
#include <math.h>
#include <string.h>
#include <pthread.h>
#include <sys/sysinfo.h>
#include <errno.h>
#include <limits.h>
#include <emmintrin.h>  // SSE2 intrinsics

typedef uint64_t u64;
typedef uint32_t u32;
typedef uint8_t u8;

enum { WHEEL = 30, RESIDUES = 8 };
static const int residues[RESIDUES] = {1,7,11,13,17,19,23,29};

static inline void bitset_set(u8 *b, size_t i) { b[i>>3] |= (u8)(1u << (i&7)); }
static inline int bitset_get(const u8 *b, size_t i) { return (b[i>>3] >> (i&7)) & 1; }

void simple_sieve(u32 limit, u32 **primes, size_t *pcnt) {
    u32 size = limit + 1;
    u8 *is_comp = calloc(size,1);
    for (u32 i=2;i*i<=limit;i++) if (!is_comp[i]) {
        u32 step = i;
        u32 start = i*i;
        for (u32 j = start; j <= limit; j += step) is_comp[j] = 1;
    }
    size_t cap = 1024; *primes = malloc(cap * sizeof(u32)); *pcnt = 0;
    for (u32 i=2;i<=limit;i++) if (!is_comp[i]) {
        if (*pcnt >= cap) { cap *= 2; *primes = realloc(*primes, cap * sizeof(u32)); }
        (*primes)[(*pcnt)++] = i;
    }
    free(is_comp);
}

typedef struct { u32 p; u64 first_mult; } baseprime_t;

typedef struct {
    u64 seg_low, seg_high, base_block;
    baseprime_t *bp; size_t bp_count;
    u8 *bits;
    char *outbuf; size_t outbuf_cap; size_t outbuf_len;
} seg_task_t;

static inline int u64_to_dec(char *buf, u64 v) {
    char tmp[32]; int pos=0;
    if (v==0) { buf[0]='0'; return 1; }
    while (v) { tmp[pos++] = '0' + (v % 10); v /= 10; }
    for (int i=0;i<pos;i++) buf[i]=tmp[pos-1-i];
    return pos;
}

void *mark_segment(void *arg) {
    seg_task_t *t = (seg_task_t*)arg;
    u64 low = t->seg_low, high = t->seg_high;
    if (low > high) { t->outbuf_len = 0; return NULL; }

    u64 base_block = t->base_block;
    size_t blocks = (size_t)((high - base_block) / WHEEL) + 1;
    size_t total_slots = blocks * RESIDUES;
    size_t bitbytes = (total_slots + 7) >> 3;
    if (bitbytes < 1) bitbytes = 1;
    memset(t->bits, 0, bitbytes);

    int residue_map[WHEEL];
    for (int i=0;i<WHEEL;i++) residue_map[i] = -1;
    for (int i=0;i<RESIDUES;i++) residue_map[residues[i]] = i;

    /* ensure outbuf exists */
    if (!t->outbuf) {
        t->outbuf_cap = 1024;
        t->outbuf = malloc(t->outbuf_cap);
        t->outbuf_len = 0;
    }

    for (size_t i=0;i<t->bp_count;i++) {
        u32 p = t->bp[i].p;
        if (p <= 5) continue;
        u64 start = t->bp[i].first_mult;
        if (start < base_block) start = base_block;
        for (u64 j = start; j <= high; j += (u64)p) {
            if (j < low) continue;
            u64 offset = j - base_block;
            u64 blk = offset / WHEEL;
            int r = (int)(offset % WHEEL);
            int ridx = residue_map[r];
            if (ridx >= 0) {
                size_t slot = (size_t)blk * RESIDUES + (size_t)ridx;
                bitset_set(t->bits, slot);
            }
        }
    }

    size_t off = 0;

    // SSE2-accelerated scan of bitset: process 16 bytes at a time (CORRIGIDO)
    size_t bytes = (total_slots + 7) >> 3;
    size_t bit_index = 0; // slot index
    size_t i = 0;
    __m128i all_ff = _mm_set1_epi8((char)0xFF);
    for (; i + 16 <= bytes; i += 16) {
        __m128i v = _mm_loadu_si128((const __m128i*)(t->bits + i));
        int mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, all_ff));
        if (mask == 0xFFFF) { // all 16 bytes == 0xFF => all slots composite, skip
            bit_index += 16 * 8;
            continue;
        }
        for (int by = 0; by < 16; ++by) {
            u8 byte = t->bits[i + by];
            if (byte == 0xFF) { bit_index += 8; continue; } // all composite
            for (int bbit = 0; bbit < 8; ++bbit, ++bit_index) {
                if (bit_index >= total_slots) break;
                if ((byte >> bbit) & 1) continue; // marked composite
                size_t slot = bit_index;
                size_t blk = slot / RESIDUES;
                int ri = slot % RESIDUES;
                u64 val = base_block + (u64)blk * WHEEL + (u64)residues[ri];
                if (val < low || val > high) continue;
                if (off + 22 > t->outbuf_cap) {
                    size_t newcap = t->outbuf_cap * 2;
                    if (newcap < off + 22) newcap = off + 22;
                    char *nb = realloc(t->outbuf, newcap);
                    if (!nb) {
                        fwrite(t->outbuf, 1, off, stdout);
                        off = 0;
                        nb = realloc(t->outbuf, newcap);
                        if (!nb) { free(t->outbuf); t->outbuf = NULL; t->outbuf_cap = 0; t->outbuf_len = 0; return NULL; }
                    }
                    t->outbuf = nb;
                    t->outbuf_cap = newcap;
                }
                int len = u64_to_dec(t->outbuf + off, val);
                t->outbuf[off + len] = '\n';
                off += len + 1;
            }
            if (bit_index >= total_slots) break;
        }
    }
    // tail bytes
    for (; i < bytes; ++i) {
        u8 byte = t->bits[i];
        for (int bbit = 0; bbit < 8; ++bbit) {
            size_t slot = (size_t)(i * 8 + bbit);
            if (slot >= total_slots) break;
            if ( (byte >> bbit) & 1 ) continue;
            size_t blk = slot / RESIDUES;
            int ri = slot % RESIDUES;
            u64 val = base_block + (u64)blk * WHEEL + (u64)residues[ri];
            if (val < low || val > high) continue;
            if (off + 22 > t->outbuf_cap) {
                size_t newcap = t->outbuf_cap * 2;
                if (newcap < off + 22) newcap = off + 22;
                char *nb = realloc(t->outbuf, newcap);
                if (!nb) {
                    fwrite(t->outbuf, 1, off, stdout);
                    off = 0;
                    nb = realloc(t->outbuf, newcap);
                    if (!nb) { free(t->outbuf); t->outbuf = NULL; t->outbuf_cap = 0; t->outbuf_len = 0; return NULL; }
                }
                t->outbuf = nb;
                t->outbuf_cap = newcap;
            }
            int len = u64_to_dec(t->outbuf + off, val);
            t->outbuf[off + len] = '\n';
            off += len + 1;
        }
    }
    t->outbuf_len = off;
    return NULL;
}

static void prepare_baseprimes(const u32 *base_primes, size_t base_count,
                               u64 base_block, u64 high_limit,
                               baseprime_t *out_bp, size_t *out_n) {
    size_t n = 0;
    for (size_t i=0;i<base_count;i++) {
        u32 p = base_primes[i];
        if (p <= 5) continue;
        u64 p64 = p;
        u64 start = (base_block + p64 - 1) / p64 * p64;
        u64 p2 = p64 * (u64)p64;
        if (start < p2) start = p2;
        if (start > high_limit) continue;
        out_bp[n].p = p;
        out_bp[n].first_mult = start;
        n++;
    }
    *out_n = n;
}

int main(int argc, char **argv) {
    u64 N = UINT64_MAX; /* iterar até o máximo de u64 (prático "infinito") */

    setvbuf(stdout, NULL, _IOFBF, 1<<20);
    if (2 <= N) fputs("2\n", stdout);
    if (3 <= N) fputs("3\n", stdout);
    if (5 <= N) fputs("5\n", stdout);

    u64 limit = (u64)floor(sqrt((long double)N)) + 1;
    u32 *base_primes = NULL; size_t base_count = 0;
    simple_sieve((u32)limit, &base_primes, &base_count);

    int nprocs = get_nprocs(); if (nprocs < 1) nprocs = 1;

    u64 SEG_BYTES = (1ull<<20) * 4;
    u64 SEG_VALUES = SEG_BYTES;
    u64 low = 7;

    pthread_t *threads = malloc(sizeof(pthread_t) * nprocs);
    seg_task_t *tasks = calloc(nprocs, sizeof(seg_task_t));

    size_t max_blocks = (size_t)((SEG_VALUES + WHEEL - 1) / WHEEL) + 8;
    size_t max_slots = max_blocks * RESIDUES;
    size_t bitbytes = (max_slots + 7) >> 3;
    if (bitbytes < 1) bitbytes = 1;
    for (int i=0;i<nprocs;i++) {
        void *bitsbuf = NULL;
        if (posix_memalign(&bitsbuf, 64, bitbytes) != 0) bitsbuf = malloc(bitbytes);
        if (!bitsbuf) { fprintf(stderr,"alloc failed\n"); return 1; }
        tasks[i].bits = bitsbuf;
        tasks[i].outbuf_cap = 1024;
        tasks[i].outbuf = malloc(tasks[i].outbuf_cap);
        if (!tasks[i].outbuf) { fprintf(stderr,"alloc failed\n"); return 1; }
        tasks[i].outbuf_len = 0;
    }

    baseprime_t *bp_tbl = malloc(sizeof(baseprime_t) * base_count);

    while (1) {
        u64 high;
        if (low > (UINT64_MAX - SEG_VALUES)) {
            high = UINT64_MAX;
        } else {
            high = low + SEG_VALUES - 1;
        }

        u64 base_block = (low / WHEEL) * WHEEL;
        u64 segment_span = (high >= base_block) ? (high - base_block + 1) : 0;

        size_t bp_used = 0;
        prepare_baseprimes(base_primes, base_count, base_block, high, bp_tbl, &bp_used);

        for (int t=0;t<nprocs;t++) {
            u64 sub_low = base_block + (segment_span * t) / nprocs;
            u64 sub_high = base_block + (segment_span * (t+1)) / nprocs - 1;
            if (sub_low < low) sub_low = low;
            if (sub_high > high) sub_high = high;
            if (sub_low > sub_high) {
                tasks[t].seg_low = 1; tasks[t].seg_high = 0; tasks[t].bp = NULL; tasks[t].bp_count = 0; tasks[t].outbuf_len = 0;
                continue;
            }
            tasks[t].seg_low = sub_low;
            tasks[t].seg_high = sub_high;
            tasks[t].base_block = base_block;

            baseprime_t *local_bp = malloc(sizeof(baseprime_t) * (bp_used ? bp_used : 1));
            if (!local_bp) { fprintf(stderr,"alloc failed\n"); return 1; }
            size_t local_n = 0;
            for (size_t i=0;i<bp_used;i++) {
                baseprime_t b = bp_tbl[i];
                u64 start = b.first_mult;
                if (start < sub_low) {
                    u64 p = b.p;
                    u64 k = (sub_low - start + p - 1) / p;
                    start += k * p;
                }
                if (start > sub_high) continue;
                local_bp[local_n].p = b.p;
                local_bp[local_n].first_mult = start;
                local_n++;
            }
            tasks[t].bp = local_bp;
            tasks[t].bp_count = local_n;
            tasks[t].outbuf_len = 0;
            pthread_create(&threads[t], NULL, mark_segment, &tasks[t]);
        }

        for (int t=0;t<nprocs;t++) {
            pthread_join(threads[t], NULL);
            if (tasks[t].outbuf_len > 0) {
                fwrite(tasks[t].outbuf, 1, tasks[t].outbuf_len, stdout);
            }
            if (tasks[t].bp) { free(tasks[t].bp); tasks[t].bp = NULL; }
        }

        if (high == UINT64_MAX) break;
        low = high + 1;
    }

    for (int i=0;i<nprocs;i++) { free(tasks[i].bits); free(tasks[i].outbuf); }
    free(tasks); free(threads); free(base_primes); free(bp_tbl);
    return 0;
}

