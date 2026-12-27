/*
 * Arena allocator with a simple hash table on top, written in the spirit of
 * the low-level engines in this repository: no standard containers, one big
 * block of memory, and pointers instead of references.
 *
 * The arena hands out bump-allocated chunks and never frees individually;
 * the whole arena is released at once. The hash table stores (key, value)
 * pairs inside the arena and uses open addressing with a power-of-two table
 * size, so the probe mask is just size - 1.
 *
 * Build: cc -O2 -std=c11 arena_hash.c -o arena_hash
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* Arena                                                              */
/* ------------------------------------------------------------------ */

typedef struct Block {
    unsigned char *mem;    /* the malloc'd block */
    struct Block *next;    /* next block in the chain, newest first */
} Block;

typedef struct Arena {
    unsigned char *base;   /* start of the current block */
    unsigned char *cur;    /* bump pointer */
    unsigned char *end;    /* one past the last usable byte */
    size_t block_size;     /* size of each chained block */
    Block *blocks;         /* head of the block chain */
    size_t used;           /* bytes handed out across all blocks */
} Arena;

static Arena *arena_new(size_t block_size) {
    Arena *a = malloc(sizeof(Arena));
    if (!a) return NULL;
    a->block_size = block_size ? block_size : 64 * 1024;
    a->blocks = NULL;
    a->used = 0;
    a->base = a->cur = a->end = NULL;
    return a;
}

/* Allocate a block of at least `need` bytes (at least block_size) and make it
 * current. A request larger than block_size gets its own dedicated block, so
 * the bump loop below always terminates. Returns NULL on failure. */
static int arena_grow(Arena *a, size_t need) {
    size_t sz = a->block_size;
    if (need > sz) sz = need;
    unsigned char *block = malloc(sz);
    if (!block) return 0;
    a->base = block;
    a->cur = block;
    a->end = block + sz;
    /* Chain the new block at the head so arena_free can walk it later. */
    struct Block *b = malloc(sizeof(struct Block));
    if (!b) { free(block); return 0; }
    b->mem = block;
    b->next = a->blocks;
    a->blocks = b;
    return 1;
}

/* Bump-allocate n bytes with the given alignment. The returned pointer is
 * valid until arena_free(a). Alignment must be a power of two. */
static void *arena_alloc(Arena *a, size_t n, size_t align) {
    if (align == 0) align = sizeof(void *);
    /* Make sure the current block can serve this request. arena_grow is given
     * n + align so an oversized request is served by a block that can hold it,
     * which guarantees the loop makes progress instead of spinning. */
    while (a->cur + n + align > a->end) {
        if (!arena_grow(a, n + align)) return NULL;
    }
    /* Round the bump pointer up to the requested alignment. */
    uintptr_t raw = (uintptr_t)a->cur;
    uintptr_t aligned = (raw + align - 1) & ~(uintptr_t)(align - 1);
    void *ptr = (void *)aligned;
    a->cur = (unsigned char *)aligned + n;
    a->used += n;
    return ptr;
}

/* Duplicate a NUL-terminated string into the arena. */
static char *arena_strdup(Arena *a, const char *s) {
    size_t n = strlen(s) + 1;
    char *dst = arena_alloc(a, n, 1);
    if (dst) memcpy(dst, s, n);
    return dst;
}

/* Release every block. Pointers into the arena are invalid afterwards. */
static void arena_free(Arena *a) {
    if (!a) return;
    for (Block *b = a->blocks; b; ) {
        Block *next = b->next;
        free(b->mem);
        free(b);
        b = next;
    }
    free(a);
}

/* ------------------------------------------------------------------ */
/* Hash table over the arena                                          */
/* ------------------------------------------------------------------ */

typedef struct Entry {
    const char *key;   /* arena-allocated */
    uint64_t value;    /* payload */
    int taken;         /* 1 if this slot holds a live entry */
} Entry;

typedef struct HashTable {
    Entry *slots;      /* power-of-two array, arena-allocated */
    size_t mask;       /* slots - 1 */
    size_t count;      /* live entries */
    Arena *arena;
} HashTable;

/* FNV-1a, 64 bit: small, fast, good enough for keys that are not adversarial. */
static uint64_t fnv1a(const char *s) {
    uint64_t h = 1469598103934665603ULL;
    while (*s) {
        h ^= (unsigned char)*s++;
        h *= 1099511628211ULL;
    }
    return h;
}

static int ht_init(HashTable *t, Arena *arena, size_t min_slots) {
    size_t n = 8;
    while (n < min_slots) n <<= 1;
    t->slots = arena_alloc(arena, n * sizeof(Entry), _Alignof(Entry));
    if (!t->slots) return 0;
    memset(t->slots, 0, n * sizeof(Entry));
    t->mask = n - 1;
    t->count = 0;
    t->arena = arena;
    return 1;
}

static Entry *ht_find(HashTable *t, const char *key) {
    uint64_t h = fnv1a(key);
    size_t i = h & t->mask;
    /* Linear probing; stops at the first empty slot. */
    for (;;) {
        Entry *e = &t->slots[i];
        if (!e->taken) return NULL;
        if (e->key && strcmp(e->key, key) == 0) return e;
        i = (i + 1) & t->mask;
    }
}

static int ht_grow(HashTable *t) {
    size_t old_n = t->mask + 1;
    Entry *old = t->slots;
    size_t new_n = old_n << 1;
    Entry *slots = arena_alloc(t->arena, new_n * sizeof(Entry), _Alignof(Entry));
    if (!slots) return 0;
    memset(slots, 0, new_n * sizeof(Entry));
    t->slots = slots;
    t->mask = new_n - 1;
    /* Reinsert everything that was live. */
    for (size_t i = 0; i < old_n; i++) {
        if (!old[i].taken) continue;
        uint64_t h = fnv1a(old[i].key);
        size_t j = h & t->mask;
        while (t->slots[j].taken) j = (j + 1) & t->mask;
        t->slots[j] = old[i];
    }
    return 1;
}

static Entry *ht_put(HashTable *t, const char *key, uint64_t value) {
    if ((t->count + 1) * 4 > (t->mask + 1) * 3) {
        if (!ht_grow(t)) return NULL;
    }
    Entry *e = ht_find(t, key);
    if (e) { e->value = value; return e; }
    uint64_t h = fnv1a(key);
    size_t i = h & t->mask;
    while (t->slots[i].taken) i = (i + 1) & t->mask;
    t->slots[i].key = arena_strdup(t->arena, key);
    t->slots[i].value = value;
    t->slots[i].taken = 1;
    t->count++;
    return &t->slots[i];
}

/* ------------------------------------------------------------------ */
/* A small self-test                                                  */
/* ------------------------------------------------------------------ */

int main(void) {
    Arena *arena = arena_new(1 << 16);
    if (!arena) { fprintf(stderr, "arena_new failed\n"); return 1; }

    HashTable t;
    if (!ht_init(&t, arena, 1024)) { fprintf(stderr, "ht_init failed\n"); return 1; }

    const char *keys[] = {"alpha", "beta", "gamma", "delta", "epsilon"};
    for (int i = 0; i < 5; i++) {
        if (!ht_put(&t, keys[i], (uint64_t)(i + 1) * 1000)) {
            fprintf(stderr, "ht_put failed\n"); return 1;
        }
    }
    /* Update an existing key. */
    ht_put(&t, "gamma", 7777);

    int ok = 1;
    for (int i = 0; i < 5; i++) {
        Entry *e = ht_find(&t, keys[i]);
        uint64_t want = (i == 2) ? 7777 : (uint64_t)(i + 1) * 1000;
        if (!e || e->value != want) { ok = 0; break; }
    }
    /* A key that was never inserted must be absent. */
    if (ht_find(&t, "zeta")) ok = 0;

    printf("count=%zu used=%zu bytes ok=%s\n", t.count, arena->used, ok ? "yes" : "no");

    /* Stress: insert enough to force several grows. */
    for (int i = 0; i < 5000; i++) {
        char key[32];
        snprintf(key, sizeof(key), "k%d", i);
        ht_put(&t, key, (uint64_t)i);
    }
    int stress_ok = 1;
    for (int i = 0; i < 5000; i++) {
        char key[32];
        snprintf(key, sizeof(key), "k%d", i);
        Entry *e = ht_find(&t, key);
        if (!e || e->value != (uint64_t)i) { stress_ok = 0; break; }
    }
    printf("after stress: count=%zu ok=%s\n", t.count, stress_ok ? "yes" : "no");

    arena_free(arena);
    return (ok && stress_ok) ? 0 : 1;
}