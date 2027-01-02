// Native C23 bridge for deng-blood: PortAudio 16 kHz mono capture/playback
// and a persistent local stdio pipe to worker/asr_worker.py (zero HTTP).
#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <portaudio.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define DENG_SAMPLE_RATE 16000
#define DENG_MAX_SAMPLES (DENG_SAMPLE_RATE * 30)

enum {
    ASR_STOPPED = 0,
    ASR_LOADING = 1,
    ASR_READY = 2,
    ASR_TRANSCRIBING = 3,
    ASR_RESULT_READY = 4,
    ASR_ERROR = 5,
};

// ---------------- Audio state ----------------

static pthread_mutex_t g_audio_mu = PTHREAD_MUTEX_INITIALIZER;
static bool g_pa_inited = false;
static PaStream *g_rec_stream = NULL;
static float g_samples[DENG_MAX_SAMPLES];
static _Atomic uint64_t g_sample_count = 0;
static _Atomic uint32_t g_level_bits = 0; // float bit-pattern
static _Atomic uint64_t g_rec_start_ns = 0;
static _Atomic bool g_recording = false;
static _Atomic bool g_playing = false;
static _Atomic bool g_stop_play_req = false;
static pthread_t g_play_thread;
static bool g_play_thread_alive = false;

static float *g_play_buf = NULL;
static uint64_t g_play_len = 0;

static uint64_t now_mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void store_level(float v) {
    if (v < 0.0f) v = 0.0f;
    if (v > 1.0f) v = 1.0f;
    uint32_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    atomic_store_explicit(&g_level_bits, bits, memory_order_relaxed);
}

static int record_cb(
    const void *input,
    void *output,
    unsigned long frames,
    const PaStreamCallbackTimeInfo *time_info,
    PaStreamCallbackFlags status_flags,
    void *user_data
) {
    (void)output;
    (void)time_info;
    (void)status_flags;
    (void)user_data;

    if (!input) {
        store_level(0.0f);
        return paContinue;
    }

    const float *in = (const float *)input;
    uint64_t cur = atomic_load_explicit(&g_sample_count, memory_order_relaxed);
    double sum_sq = 0.0;
    for (unsigned long i = 0; i < frames; i++) {
        float s = in[i];
        sum_sq += (double)s * (double)s;
        if (cur < DENG_MAX_SAMPLES) {
            g_samples[cur++] = s;
        }
    }
    atomic_store_explicit(&g_sample_count, cur, memory_order_release);

    float rms = (float)sqrt(sum_sq / (double)(frames > 0 ? frames : 1));
    store_level(rms * 8.0f);
    return cur >= DENG_MAX_SAMPLES ? paComplete : paContinue;
}

int32_t deng_audio_init(void) {
    pthread_mutex_lock(&g_audio_mu);
    if (g_pa_inited) {
        pthread_mutex_unlock(&g_audio_mu);
        return 0;
    }
    PaError err = Pa_Initialize();
    if (err == paNoError) {
        g_pa_inited = true;
    } else {
        fprintf(stderr, "deng-blood: Pa_Initialize failed: %s\n", Pa_GetErrorText(err));
    }
    pthread_mutex_unlock(&g_audio_mu);
    return err == paNoError ? 0 : -1;
}

void deng_audio_stop_play(void) {
    atomic_store_explicit(&g_stop_play_req, true, memory_order_release);
    pthread_t th;
    bool join = false;
    pthread_mutex_lock(&g_audio_mu);
    if (g_play_thread_alive) {
        th = g_play_thread;
        g_play_thread_alive = false;
        join = true;
    }
    pthread_mutex_unlock(&g_audio_mu);
    if (join) {
        pthread_join(th, NULL);
    }
    atomic_store_explicit(&g_playing, false, memory_order_release);
}

void deng_audio_shutdown(void) {
    deng_audio_stop_play();
    pthread_mutex_lock(&g_audio_mu);
    if (g_rec_stream) {
        Pa_StopStream(g_rec_stream);
        Pa_CloseStream(g_rec_stream);
        g_rec_stream = NULL;
    }
    atomic_store_explicit(&g_recording, false, memory_order_release);
    if (g_pa_inited) {
        Pa_Terminate();
        g_pa_inited = false;
    }
    free(g_play_buf);
    g_play_buf = NULL;
    g_play_len = 0;
    pthread_mutex_unlock(&g_audio_mu);
}

int32_t deng_audio_start_record(void) {
    deng_audio_stop_play();
    if (deng_audio_init() != 0) {
        return -1;
    }
    pthread_mutex_lock(&g_audio_mu);
    if (g_rec_stream) {
        pthread_mutex_unlock(&g_audio_mu);
        return -2;
    }
    atomic_store_explicit(&g_sample_count, 0, memory_order_release);
    store_level(0.0f);
    atomic_store_explicit(&g_rec_start_ns, now_mono_ns(), memory_order_release);

    PaStream *stream = NULL;
    PaError err = Pa_OpenDefaultStream(
        &stream,
        1,
        0,
        paFloat32,
        (double)DENG_SAMPLE_RATE,
        paFramesPerBufferUnspecified,
        record_cb,
        NULL
    );
    if (err != paNoError || !stream) {
        fprintf(stderr, "deng-blood: Pa_OpenDefaultStream failed: %s\n", Pa_GetErrorText(err));
        pthread_mutex_unlock(&g_audio_mu);
        return -3;
    }
    err = Pa_StartStream(stream);
    if (err != paNoError) {
        fprintf(stderr, "deng-blood: Pa_StartStream failed: %s\n", Pa_GetErrorText(err));
        Pa_CloseStream(stream);
        pthread_mutex_unlock(&g_audio_mu);
        return -4;
    }
    g_rec_stream = stream;
    atomic_store_explicit(&g_recording, true, memory_order_release);
    pthread_mutex_unlock(&g_audio_mu);
    return 0;
}

int64_t deng_audio_stop_record(void) {
    pthread_mutex_lock(&g_audio_mu);
    PaStream *stream = g_rec_stream;
    g_rec_stream = NULL;
    atomic_store_explicit(&g_recording, false, memory_order_release);
    store_level(0.0f);
    pthread_mutex_unlock(&g_audio_mu);

    if (stream) {
        Pa_StopStream(stream);
        Pa_CloseStream(stream);
    }
    return (int64_t)atomic_load_explicit(&g_sample_count, memory_order_acquire);
}

float deng_audio_level(void) {
    uint32_t bits = atomic_load_explicit(&g_level_bits, memory_order_relaxed);
    float v = 0.0f;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

uint64_t deng_audio_elapsed_ms(void) {
    if (!atomic_load_explicit(&g_recording, memory_order_acquire)) {
        uint64_t count = atomic_load_explicit(&g_sample_count, memory_order_acquire);
        return (count * 1000ULL) / DENG_SAMPLE_RATE;
    }
    uint64_t start = atomic_load_explicit(&g_rec_start_ns, memory_order_acquire);
    uint64_t now = now_mono_ns();
    if (now <= start) return 0;
    return (now - start) / 1000000ULL;
}

uint64_t deng_audio_sample_count(void) {
    return atomic_load_explicit(&g_sample_count, memory_order_acquire);
}

uint64_t deng_audio_copy_samples(float *dst, size_t cap) {
    if (!dst || cap == 0) return 0;
    uint64_t count = atomic_load_explicit(&g_sample_count, memory_order_acquire);
    if (count > cap) count = cap;
    pthread_mutex_lock(&g_audio_mu);
    memcpy(dst, g_samples, count * sizeof(float));
    pthread_mutex_unlock(&g_audio_mu);
    return count;
}

static void *play_worker(void *arg) {
    (void)arg;
    PaStream *stream = NULL;
    PaError err = Pa_OpenDefaultStream(
        &stream,
        0,
        1,
        paFloat32,
        (double)DENG_SAMPLE_RATE,
        512,
        NULL,
        NULL
    );
    if (err == paNoError && stream) {
        if (Pa_StartStream(stream) == paNoError) {
            uint64_t off = 0;
            while (off < g_play_len && !atomic_load_explicit(&g_stop_play_req, memory_order_acquire)) {
                unsigned long chunk = 512;
                if (off + chunk > g_play_len) {
                    chunk = (unsigned long)(g_play_len - off);
                }
                if (Pa_WriteStream(stream, g_play_buf + off, chunk) != paNoError) {
                    break;
                }
                off += chunk;
            }
            Pa_StopStream(stream);
        }
        Pa_CloseStream(stream);
    }
    atomic_store_explicit(&g_playing, false, memory_order_release);
    return NULL;
}

static pthread_mutex_t g_play_mu = PTHREAD_MUTEX_INITIALIZER;

int32_t deng_audio_play_last(void) {
    pthread_mutex_lock(&g_play_mu);
    deng_audio_stop_play();
    if (deng_audio_init() != 0) {
        pthread_mutex_unlock(&g_play_mu);
        return -1;
    }
    pthread_mutex_lock(&g_audio_mu);
    uint64_t count = atomic_load_explicit(&g_sample_count, memory_order_acquire);
    if (count == 0 || atomic_load_explicit(&g_recording, memory_order_acquire)) {
        pthread_mutex_unlock(&g_audio_mu);
        pthread_mutex_unlock(&g_play_mu);
        return -2;
    }
    float *copy = (float *)realloc(g_play_buf, count * sizeof(float));
    if (!copy) {
        pthread_mutex_unlock(&g_audio_mu);
        pthread_mutex_unlock(&g_play_mu);
        return -3;
    }
    g_play_buf = copy;
    g_play_len = count;
    memcpy(g_play_buf, g_samples, count * sizeof(float));
    atomic_store_explicit(&g_stop_play_req, false, memory_order_release);
    atomic_store_explicit(&g_playing, true, memory_order_release);
    if (pthread_create(&g_play_thread, NULL, play_worker, NULL) != 0) {
        atomic_store_explicit(&g_playing, false, memory_order_release);
        pthread_mutex_unlock(&g_audio_mu);
        pthread_mutex_unlock(&g_play_mu);
        return -4;
    }
    g_play_thread_alive = true;
    pthread_mutex_unlock(&g_audio_mu);
    pthread_mutex_unlock(&g_play_mu);
    return 0;
}

int32_t deng_audio_is_playing(void) {
    return atomic_load_explicit(&g_playing, memory_order_acquire) ? 1 : 0;
}

// ---------------- Persistent ASR stdio worker ----------------

static pthread_mutex_t g_asr_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int32_t g_asr_state = ASR_STOPPED;
static pid_t g_asr_pid = -1;
static int g_asr_stdin = -1;
static pthread_t g_asr_reader;
static bool g_asr_reader_alive = false;
static char g_asr_model[256];
static char g_asr_result[16384];
static uint64_t g_asr_result_len = 0;
static uint64_t g_asr_cpu_ms = 0;
static char g_asr_error[1024];
static char g_pending_pcm[512];

static char *dup_slice(const uint8_t *ptr, size_t len) {
    char *s = (char *)malloc(len + 1);
    if (!s) return NULL;
    if (len > 0 && ptr) memcpy(s, ptr, len);
    s[len] = '\0';
    return s;
}

static void append_utf8(char *out, size_t cap, size_t *pos, uint32_t cp) {
    if (cp < 0x80) {
        if (*pos + 1 < cap) out[(*pos)++] = (char)cp;
    } else if (cp < 0x800) {
        if (*pos + 2 < cap) {
            out[(*pos)++] = (char)(0xC0 | (cp >> 6));
            out[(*pos)++] = (char)(0x80 | (cp & 0x3F));
        }
    } else if (cp < 0x10000) {
        if (*pos + 3 < cap) {
            out[(*pos)++] = (char)(0xE0 | (cp >> 12));
            out[(*pos)++] = (char)(0x80 | ((cp >> 6) & 0x3F));
            out[(*pos)++] = (char)(0x80 | (cp & 0x3F));
        }
    } else if (cp <= 0x10FFFF) {
        if (*pos + 4 < cap) {
            out[(*pos)++] = (char)(0xF0 | (cp >> 18));
            out[(*pos)++] = (char)(0x80 | ((cp >> 12) & 0x3F));
            out[(*pos)++] = (char)(0x80 | ((cp >> 6) & 0x3F));
            out[(*pos)++] = (char)(0x80 | (cp & 0x3F));
        }
    }
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static uint32_t parse_hex4(const char *p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int d = hex_val(p[i]);
        if (d < 0) return 0;
        v = (v << 4) | (uint32_t)d;
    }
    return v;
}

static bool json_get_string(const char *json, const char *key, char *out, size_t cap, size_t *out_len) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return false;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    if (*p != ':') return false;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '"') return false;
    p++;

    size_t pos = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            switch (*p) {
                case '"': if (pos + 1 < cap) out[pos++] = '"'; p++; break;
                case '\\': if (pos + 1 < cap) out[pos++] = '\\'; p++; break;
                case '/': if (pos + 1 < cap) out[pos++] = '/'; p++; break;
                case 'b': if (pos + 1 < cap) out[pos++] = '\b'; p++; break;
                case 'f': if (pos + 1 < cap) out[pos++] = '\f'; p++; break;
                case 'n': if (pos + 1 < cap) out[pos++] = '\n'; p++; break;
                case 'r': if (pos + 1 < cap) out[pos++] = '\r'; p++; break;
                case 't': if (pos + 1 < cap) out[pos++] = '\t'; p++; break;
                case 'u':
                    if (p[1] && p[2] && p[3] && p[4]) {
                        uint32_t cp = parse_hex4(p + 1);
                        p += 5;
                        if (cp >= 0xD800 && cp <= 0xDBFF && p[0] == '\\' && p[1] == 'u' &&
                            p[2] && p[3] && p[4] && p[5]) {
                            uint32_t lo = parse_hex4(p + 2);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                p += 6;
                            }
                        }
                        append_utf8(out, cap, &pos, cp);
                    } else {
                        p++;
                    }
                    break;
                default:
                    if (pos + 1 < cap) out[pos++] = *p;
                    p++;
                    break;
            }
        } else {
            if (pos + 1 < cap) out[pos++] = *p;
            p++;
        }
    }
    if (cap > 0) out[pos < cap ? pos : cap - 1] = '\0';
    if (out_len) *out_len = pos;
    return true;
}

static uint64_t json_get_u64(const char *json, const char *key) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    if (*p != ':') return 0;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    return (uint64_t)strtoull(p, NULL, 10);
}

static void cleanup_pending_pcm_locked(void) {
    if (g_pending_pcm[0] != '\0') {
        unlink(g_pending_pcm);
        g_pending_pcm[0] = '\0';
    }
}

static void *asr_reader_main(void *arg) {
    int fd = *(int *)arg;
    free(arg);
    FILE *fp = fdopen(fd, "r");
    if (!fp) {
        close(fd);
        pthread_mutex_lock(&g_asr_mu);
        snprintf(g_asr_error, sizeof(g_asr_error), "Failed to read ASR worker pipe.");
        atomic_store_explicit(&g_asr_state, ASR_ERROR, memory_order_release);
        pthread_mutex_unlock(&g_asr_mu);
        return NULL;
    }

    char *line = NULL;
    size_t cap = 0;
    ssize_t n = 0;
    while ((n = getline(&line, &cap, fp)) > 0) {
        (void)n;
        char ev[64];
        if (!json_get_string(line, "event", ev, sizeof(ev), NULL)) {
            continue;
        }
        pthread_mutex_lock(&g_asr_mu);
        if (strcmp(ev, "ready") == 0) {
            json_get_string(line, "model", g_asr_model, sizeof(g_asr_model), NULL);
            atomic_store_explicit(&g_asr_state, ASR_READY, memory_order_release);
        } else if (strcmp(ev, "result") == 0) {
            size_t tlen = 0;
            json_get_string(line, "text", g_asr_result, sizeof(g_asr_result), &tlen);
            g_asr_result_len = (uint64_t)tlen;
            g_asr_cpu_ms = json_get_u64(line, "cpu_ms");
            cleanup_pending_pcm_locked();
            atomic_store_explicit(&g_asr_state, ASR_RESULT_READY, memory_order_release);
        } else if (strcmp(ev, "error") == 0) {
            json_get_string(line, "message", g_asr_error, sizeof(g_asr_error), NULL);
            cleanup_pending_pcm_locked();
            atomic_store_explicit(&g_asr_state, ASR_ERROR, memory_order_release);
        }
        pthread_mutex_unlock(&g_asr_mu);
    }

    free(line);
    fclose(fp);

    pthread_mutex_lock(&g_asr_mu);
    cleanup_pending_pcm_locked();
    int32_t st = atomic_load_explicit(&g_asr_state, memory_order_acquire);
    if (st == ASR_LOADING || st == ASR_TRANSCRIBING) {
        snprintf(g_asr_error, sizeof(g_asr_error), "ASR worker exited unexpectedly.");
        atomic_store_explicit(&g_asr_state, ASR_ERROR, memory_order_release);
    }
    pthread_mutex_unlock(&g_asr_mu);
    return NULL;
}

void deng_asr_close(void) {
    signal(SIGPIPE, SIG_IGN);
    pthread_t th;
    bool join = false;
    pid_t pid = -1;
    int in_fd = -1;

    pthread_mutex_lock(&g_asr_mu);
    in_fd = g_asr_stdin;
    g_asr_stdin = -1;
    pid = g_asr_pid;
    g_asr_pid = -1;
    if (g_asr_reader_alive) {
        th = g_asr_reader;
        g_asr_reader_alive = false;
        join = true;
    }
    cleanup_pending_pcm_locked();
    atomic_store_explicit(&g_asr_state, ASR_STOPPED, memory_order_release);
    pthread_mutex_unlock(&g_asr_mu);

    if (in_fd >= 0) {
        if (pid > 0 && waitpid(pid, NULL, WNOHANG) == 0) {
            const char *quit_msg = "{\"cmd\":\"quit\"}\n";
            ssize_t ignored = write(in_fd, quit_msg, strlen(quit_msg));
            (void)ignored;
        }
        close(in_fd);
    }
    if (join) {
        pthread_join(th, NULL);
    }
    if (pid > 0) {
        int status = 0;
        for (int i = 0; i < 20; i++) {
            pid_t r = waitpid(pid, &status, WNOHANG);
            if (r == pid || r < 0) {
                pid = -1;
                break;
            }
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 50000000L };
            nanosleep(&ts, NULL);
        }
        if (pid > 0) {
            kill(pid, SIGTERM);
            waitpid(pid, &status, 0);
        }
    }
}

int32_t deng_asr_start(
    const uint8_t *py_ptr, size_t py_len,
    const uint8_t *worker_ptr, size_t worker_len,
    const uint8_t *model_ptr, size_t model_len,
    const uint8_t *tok_ptr, size_t tok_len
) {
    deng_asr_close();
    signal(SIGPIPE, SIG_IGN);

    char *py = dup_slice(py_ptr, py_len);
    char *worker = dup_slice(worker_ptr, worker_len);
    char *model = dup_slice(model_ptr, model_len);
    char *tok = dup_slice(tok_ptr, tok_len);
    if (!py || !worker || !model || !tok) {
        free(py);
        free(worker);
        free(model);
        free(tok);
        return -1;
    }

    int in_pipe[2] = { -1, -1 };
    int out_pipe[2] = { -1, -1 };
    if (pipe(in_pipe) != 0 || pipe(out_pipe) != 0) {
        if (in_pipe[0] >= 0) close(in_pipe[0]);
        if (in_pipe[1] >= 0) close(in_pipe[1]);
        if (out_pipe[0] >= 0) close(out_pipe[0]);
        if (out_pipe[1] >= 0) close(out_pipe[1]);
        free(py);
        free(worker);
        free(model);
        free(tok);
        return -2;
    }

    pid_t pid = fork();
    if (pid < 0) {
        close(in_pipe[0]);
        close(in_pipe[1]);
        close(out_pipe[0]);
        close(out_pipe[1]);
        free(py);
        free(worker);
        free(model);
        free(tok);
        return -3;
    }
    if (pid == 0) {
        dup2(in_pipe[0], STDIN_FILENO);
        dup2(out_pipe[1], STDOUT_FILENO);
        close(in_pipe[0]);
        close(in_pipe[1]);
        close(out_pipe[0]);
        close(out_pipe[1]);
        setenv("HF_HUB_OFFLINE", "1", 1);
        setenv("TRANSFORMERS_OFFLINE", "1", 1);
        setenv("PYTHONUNBUFFERED", "1", 1);
        if (worker[0] == '\0') {
            char *argv[] = { py, "--model-dir", model, "--tokenizer", tok, NULL };
            execv(py, argv);
        } else {
            char *argv[] = { py, worker, "--model-dir", model, "--tokenizer", tok, NULL };
            execv(py, argv);
        }
        _exit(127);
    }

    close(in_pipe[0]);
    close(out_pipe[1]);
    free(py);
    free(worker);
    free(model);
    free(tok);

    int *read_fd_arg = (int *)malloc(sizeof(int));
    if (!read_fd_arg) {
        close(in_pipe[1]);
        close(out_pipe[0]);
        kill(pid, SIGTERM);
        waitpid(pid, NULL, 0);
        return -4;
    }
    *read_fd_arg = out_pipe[0];

    pthread_mutex_lock(&g_asr_mu);
    g_asr_pid = pid;
    g_asr_stdin = in_pipe[1];
    g_asr_model[0] = '\0';
    g_asr_result[0] = '\0';
    g_asr_result_len = 0;
    g_asr_cpu_ms = 0;
    g_asr_error[0] = '\0';
    atomic_store_explicit(&g_asr_state, ASR_LOADING, memory_order_release);
    if (pthread_create(&g_asr_reader, NULL, asr_reader_main, read_fd_arg) != 0) {
        free(read_fd_arg);
        close(in_pipe[1]);
        close(out_pipe[0]);
        g_asr_stdin = -1;
        g_asr_pid = -1;
        atomic_store_explicit(&g_asr_state, ASR_ERROR, memory_order_release);
        pthread_mutex_unlock(&g_asr_mu);
        kill(pid, SIGTERM);
        waitpid(pid, NULL, 0);
        return -5;
    }
    g_asr_reader_alive = true;
    pthread_mutex_unlock(&g_asr_mu);
    return 0;
}

int32_t deng_asr_status(void) {
    return atomic_load_explicit(&g_asr_state, memory_order_acquire);
}

int32_t deng_asr_transcribe_last(int32_t hotwords_enabled) {
    int32_t st = atomic_load_explicit(&g_asr_state, memory_order_acquire);
    if (st != ASR_READY) {
        return -1;
    }
    uint64_t count = atomic_load_explicit(&g_sample_count, memory_order_acquire);
    if (count < 4800 || count > DENG_MAX_SAMPLES) {
        return -2;
    }

    const char *base = getenv("XDG_RUNTIME_DIR");
    if (!base || base[0] == '\0') base = "/tmp";
    char tmpl[512];
    snprintf(tmpl, sizeof(tmpl), "%s/deng-pcm-XXXXXX", base);
    int fd = mkstemp(tmpl);
    if (fd < 0) return -3;
    fchmod(fd, 0600);

    pthread_mutex_lock(&g_audio_mu);
    size_t total = count * sizeof(float);
    const uint8_t *src = (const uint8_t *)g_samples;
    size_t written = 0;
    while (written < total) {
        ssize_t w = write(fd, src + written, total - written);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            break;
        }
        written += (size_t)w;
    }
    pthread_mutex_unlock(&g_audio_mu);
    close(fd);

    if (written != total) {
        unlink(tmpl);
        return -4;
    }

    char esc_tmpl[1024];
    size_t ei = 0;
    for (size_t i = 0; tmpl[i] != '\0'; i++) {
        unsigned char c = (unsigned char)tmpl[i];
        if (c == '"' || c == '\\') {
            if (ei + 2 >= sizeof(esc_tmpl)) { unlink(tmpl); return -5; }
            esc_tmpl[ei++] = '\\';
            esc_tmpl[ei++] = (char)c;
        } else if (c < 0x20) {
            if (ei + 6 >= sizeof(esc_tmpl)) { unlink(tmpl); return -5; }
            ei += (size_t)snprintf(esc_tmpl + ei, sizeof(esc_tmpl) - ei, "\\u%04x", c);
        } else {
            if (ei + 1 >= sizeof(esc_tmpl)) { unlink(tmpl); return -5; }
            esc_tmpl[ei++] = (char)c;
        }
    }
    esc_tmpl[ei] = '\0';

    char cmd[1280];
    int clen = snprintf(
        cmd,
        sizeof(cmd),
        "{\"cmd\":\"transcribe\",\"pcm_path\":\"%s\",\"hotwords\":%s}\n",
        esc_tmpl,
        hotwords_enabled ? "true" : "false"
    );
    if (clen <= 0 || (size_t)clen >= sizeof(cmd)) {
        unlink(tmpl);
        return -5;
    }

    pthread_mutex_lock(&g_asr_mu);
    if (g_asr_stdin < 0 || atomic_load_explicit(&g_asr_state, memory_order_acquire) != ASR_READY) {
        pthread_mutex_unlock(&g_asr_mu);
        unlink(tmpl);
        return -6;
    }
    cleanup_pending_pcm_locked();
    snprintf(g_pending_pcm, sizeof(g_pending_pcm), "%s", tmpl);
    g_asr_result[0] = '\0';
    g_asr_result_len = 0;
    g_asr_cpu_ms = 0;
    g_asr_error[0] = '\0';
    atomic_store_explicit(&g_asr_state, ASR_TRANSCRIBING, memory_order_release);
    ssize_t wrote = write(g_asr_stdin, cmd, (size_t)clen);
    if (wrote != clen) {
        cleanup_pending_pcm_locked();
        snprintf(g_asr_error, sizeof(g_asr_error), "Failed to send audio to ASR worker.");
        atomic_store_explicit(&g_asr_state, ASR_ERROR, memory_order_release);
        pthread_mutex_unlock(&g_asr_mu);
        return -7;
    }
    pthread_mutex_unlock(&g_asr_mu);
    return 0;
}

int64_t deng_asr_take_result(uint8_t *out, size_t cap) {
    pthread_mutex_lock(&g_asr_mu);
    if (atomic_load_explicit(&g_asr_state, memory_order_acquire) != ASR_RESULT_READY) {
        pthread_mutex_unlock(&g_asr_mu);
        return -1;
    }
    uint64_t n = g_asr_result_len;
    if (out && cap > 0) {
        uint64_t copy_n = n < cap ? n : cap;
        memcpy(out, g_asr_result, copy_n);
        n = copy_n;
    } else {
        n = 0;
    }
    g_asr_result[0] = '\0';
    g_asr_result_len = 0;
    atomic_store_explicit(&g_asr_state, ASR_READY, memory_order_release);
    pthread_mutex_unlock(&g_asr_mu);
    return (int64_t)n;
}

uint64_t deng_asr_last_cpu_ms(void) {
    pthread_mutex_lock(&g_asr_mu);
    uint64_t ms = g_asr_cpu_ms;
    pthread_mutex_unlock(&g_asr_mu);
    return ms;
}

uint64_t deng_asr_copy_model(uint8_t *out, size_t cap) {
    if (!out || cap == 0) return 0;
    pthread_mutex_lock(&g_asr_mu);
    size_t len = strlen(g_asr_model);
    if (len > cap) len = cap;
    memcpy(out, g_asr_model, len);
    pthread_mutex_unlock(&g_asr_mu);
    return (uint64_t)len;
}

uint64_t deng_asr_copy_error(uint8_t *out, size_t cap) {
    if (!out || cap == 0) return 0;
    pthread_mutex_lock(&g_asr_mu);
    size_t len = strlen(g_asr_error);
    if (len > cap) len = cap;
    memcpy(out, g_asr_error, len);
    pthread_mutex_unlock(&g_asr_mu);
    return (uint64_t)len;
}

// Opens a native Linux file/folder chooser via zenity (no shell).
// dir_mode=0 picks a .gguf file; dir_mode=1 picks a CTranslate2 directory.
// Fast 16-byte GGUF header validator (never reads the whole model into RAM).
static bool tzf_path_ok(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0 || !S_ISREG(st.st_mode)) return false;
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return false;
    uint8_t hdr[4];
    size_t got = 0;
    while (got < sizeof(hdr)) {
        ssize_t r = read(fd, hdr + got, sizeof(hdr) - got);
        if (r > 0) got += (size_t)r;
        else if (r < 0 && errno == EINTR) continue;
        else break;
    }
    close(fd);
    if (got < 4) return false;
    if (hdr[0] != 'T' || hdr[1] != 'Z' || hdr[2] != 'F') return false;
    return (hdr[3] >= '1' && hdr[3] <= '9');
}

int32_t deng_validate_tzf_header(const uint8_t *path_ptr, size_t path_len) {
    char *path = dup_slice(path_ptr, path_len);
    if (!path) return 0;
    bool ok = tzf_path_ok(path);
    free(path);
    return ok ? 1 : 0;
}

int32_t deng_validate_gguf_header(const uint8_t *path_ptr, size_t path_len) {
    char *path = dup_slice(path_ptr, path_len);
    if (!path) return 0;
    struct stat st;
    if (lstat(path, &st) != 0 || !S_ISREG(st.st_mode)) {
        free(path);
        return 0;
    }
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    free(path);
    if (fd < 0) return 0;
    uint8_t hdr[16];
    size_t got = 0;
    while (got < sizeof(hdr)) {
        ssize_t r = read(fd, hdr + got, sizeof(hdr) - got);
        if (r > 0) {
            got += (size_t)r;
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    close(fd);
    if (got < 16) return 0;
    if (hdr[0] != 'G' || hdr[1] != 'G' || hdr[2] != 'U' || hdr[3] != 'F') return 0;
    uint32_t version = (uint32_t)hdr[4]
        | ((uint32_t)hdr[5] << 8)
        | ((uint32_t)hdr[6] << 16)
        | ((uint32_t)hdr[7] << 24);
    if (version != 2 && version != 3) return 0;
    uint64_t tensors = 0;
    for (int i = 0; i < 8; i++) {
        tensors |= ((uint64_t)hdr[8 + i]) << (i * 8);
    }
    return tensors > 0 ? 1 : 0;
}

static pthread_mutex_t g_pick_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int32_t g_pick_state = 0; // 0=idle, 1=running, 2=ready, 3=cancelled/error
static char g_pick_path[4096];
static size_t g_pick_len = 0;

struct PickJob {
    int read_fd;
    pid_t pid;
    int32_t dir_mode;
};

static void *pick_thread_main(void *arg) {
    struct PickJob *job = (struct PickJob *)arg;
    char buf[4096];
    size_t total = 0;
    while (total < sizeof(buf)) {
        ssize_t r = read(job->read_fd, buf + total, sizeof(buf) - total);
        if (r > 0) {
            total += (size_t)r;
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    close(job->read_fd);

    int status = 0;
    while (waitpid(job->pid, &status, 0) < 0 && errno == EINTR) {}
    int ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
    if (ok) {
        while (total > 0 && (buf[total - 1] == '\n' || buf[total - 1] == '\r')) {
            total--;
        }
        // If the user picked a CTranslate2 folder's model.bin, return its parent directory.
        if (!job->dir_mode && total > 10 && memcmp(buf + total - 10, "/model.bin", 10) == 0) {
            total -= 10;
        }
    }

    pthread_mutex_lock(&g_pick_mu);
    if (ok && total > 0) {
        memcpy(g_pick_path, buf, total);
        g_pick_len = total;
        atomic_store_explicit(&g_pick_state, 2, memory_order_release);
    } else {
        g_pick_len = 0;
        atomic_store_explicit(&g_pick_state, 3, memory_order_release);
    }
    pthread_mutex_unlock(&g_pick_mu);
    free(job);
    return NULL;
}

int32_t deng_pick_model_start(int32_t dir_mode) {
    int32_t cur = atomic_load_explicit(&g_pick_state, memory_order_acquire);
    if (cur == 1) return 1; // already open

    int pfd[2];
    if (pipe(pfd) != 0) return -1;

    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return -1;
    }
    if (pid == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        close(pfd[1]);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        if (dir_mode) {
            char *argv[] = {
                "zenity",
                "--file-selection",
                "--directory",
                "--title=Select CTranslate2 Model Folder",
                NULL,
            };
            execvp("zenity", argv);
        } else {
            char *argv[] = {
                "zenity",
                "--file-selection",
                "--title=Select Model (.gguf or CT2 model.bin)",
                "--file-filter=Models (*.gguf, model.bin) | *.gguf *.GGUF model.bin",
                "--file-filter=All files | *",
                NULL,
            };
            execvp("zenity", argv);
        }
        _exit(127);
    }

    close(pfd[1]);
    struct PickJob *job = (struct PickJob *)malloc(sizeof(struct PickJob));
    if (!job) {
        close(pfd[0]);
        kill(pid, SIGTERM);
        waitpid(pid, NULL, 0);
        return -1;
    }
    job->read_fd = pfd[0];
    job->pid = pid;
    job->dir_mode = dir_mode;

    pthread_mutex_lock(&g_pick_mu);
    g_pick_len = 0;
    atomic_store_explicit(&g_pick_state, 1, memory_order_release);
    pthread_mutex_unlock(&g_pick_mu);

    pthread_t th;
    if (pthread_create(&th, NULL, pick_thread_main, job) != 0) {
        close(pfd[0]);
        free(job);
        kill(pid, SIGTERM);
        waitpid(pid, NULL, 0);
        atomic_store_explicit(&g_pick_state, 0, memory_order_release);
        return -1;
    }
    pthread_detach(th);
    return 0;
}

int32_t deng_pick_model_status(void) {
    return atomic_load_explicit(&g_pick_state, memory_order_acquire);
}

int64_t deng_pick_model_take(uint8_t *out, size_t cap) {
    if (!out || cap == 0) return -1;
    pthread_mutex_lock(&g_pick_mu);
    int32_t st = atomic_load_explicit(&g_pick_state, memory_order_acquire);
    int64_t n = 0;
    if (st == 2) {
        n = (int64_t)(g_pick_len < cap ? g_pick_len : cap);
        memcpy(out, g_pick_path, (size_t)n);
    }
    g_pick_len = 0;
    atomic_store_explicit(&g_pick_state, 0, memory_order_release);
    pthread_mutex_unlock(&g_pick_mu);
    return n;
}

// Synchronous compatibility wrapper.
int64_t deng_pick_model_path(int32_t dir_mode, uint8_t *out, size_t cap) {
    if (deng_pick_model_start(dir_mode) < 0) return -1;
    while (deng_pick_model_status() == 1) {
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 20000000L };
        nanosleep(&ts, NULL);
    }
    return deng_pick_model_take(out, cap);
}

// ---------------- Background model download (curl + gzip/unzip, no shell) ----------------
// kind 0: download a TinyASR .tzf.gz (or plain .tzf), gunzip, validate, rename to dest.
// kind 1: download a CT2 .zip, extract, locate the checkpoint dir, rename it to dest.

static pthread_mutex_t g_dl_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int32_t g_dl_state = 0; // 0=idle, 1=running, 2=done, 3=error, 4=cancelled
static char g_dl_message[4096];
static size_t g_dl_message_len = 0;
static pid_t g_dl_child = -1;       // curl pid while downloading (guarded by g_dl_mu)
static _Atomic int g_dl_cancel = 0;  // set by deng_download_cancel(), watched by the thread
static char g_dl_tmp[4200] = "";     // in-flight temp file, polled for byte progress (g_dl_mu)
static _Atomic long g_dl_total = 0;  // Content-Length of the download, 0 when unknown

struct DlJob {
    char url[2048];
    char dest[3800];
    char parent[3800];
    int32_t kind;
};

static void dl_finish(int32_t state, const char *msg) {
    pthread_mutex_lock(&g_dl_mu);
    snprintf(g_dl_message, sizeof(g_dl_message), "%s", msg ? msg : "");
    g_dl_message_len = strlen(g_dl_message);
    atomic_store_explicit(&g_dl_state, state, memory_order_release);
    pthread_mutex_unlock(&g_dl_mu);
}

// Fork+exec a helper with a clean argv array (never a shell). stdout_path, when
// set, becomes the child's stdout. Returns the child's exit status, or -1.
static int run_child(char *const argv[], const char *stdout_path) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        if (stdout_path) {
            int fd = open(stdout_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (fd < 0) _exit(127);
            dup2(fd, STDOUT_FILENO);
            close(fd);
        }
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        execvp(argv[0], argv);
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128;
}

// Like run_child, but records the pid so deng_download_cancel() can kill the
// child mid-download.
static int run_child_cancelable(char *const argv[], const char *stdout_path) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        if (stdout_path) {
            int fd = open(stdout_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (fd < 0) _exit(127);
            dup2(fd, STDOUT_FILENO);
            close(fd);
        }
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        execvp(argv[0], argv);
        _exit(127);
    }
    pthread_mutex_lock(&g_dl_mu);
    g_dl_child = pid;
    pthread_mutex_unlock(&g_dl_mu);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    pthread_mutex_lock(&g_dl_mu);
    g_dl_child = -1;
    pthread_mutex_unlock(&g_dl_mu);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128;
}

// Case-insensitive "s starts with prefix" for header sniffing.
static int starts_ci(const char *s, const char *prefix) {
    for (size_t i = 0; prefix[i]; i++) {
        if (tolower((unsigned char)s[i]) != tolower((unsigned char)prefix[i])) return 0;
    }
    return 1;
}

static int remove_tree_c(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0) return -1;
    if (!S_ISDIR(st.st_mode)) return unlink(path);
    DIR *d = opendir(path);
    if (!d) return -1;
    struct dirent *ent;
    int rc = 0;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        char child[4096];
        if (snprintf(child, sizeof(child), "%s/%s", path, ent->d_name) >= (int)sizeof(child)) {
            rc = -1;
            continue;
        }
        rc |= remove_tree_c(child);
    }
    closedir(d);
    rc |= rmdir(path);
    return rc;
}

static bool dir_has_file(const char *dir, const char *name) {
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/%s", dir, name) >= (int)sizeof(path)) return false;
    struct stat st;
    return lstat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static bool is_ckpt_dir(const char *dir) {
    return dir_has_file(dir, "config.json") && dir_has_file(dir, "model.bin") &&
           dir_has_file(dir, "vocabulary.json");
}

// Locate the CTranslate2 checkpoint inside an extracted zip: either at the
// archive root or as its single valid subdirectory.
static bool locate_ckpt_dir(const char *extract_dir, char *out, size_t cap) {
    if (is_ckpt_dir(extract_dir)) {
        snprintf(out, cap, "%s", extract_dir);
        return true;
    }
    DIR *d = opendir(extract_dir);
    if (!d) return false;
    struct dirent *ent;
    char found[4096] = "";
    int dirs_seen = 0;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        char child[4096];
        if (snprintf(child, sizeof(child), "%s/%s", extract_dir, ent->d_name) >= (int)sizeof(child)) {
            continue;
        }
        struct stat st;
        if (lstat(child, &st) != 0 || !S_ISDIR(st.st_mode)) continue;
        dirs_seen++;
        if (is_ckpt_dir(child)) {
            snprintf(found, sizeof(found), "%s", child);
        }
    }
    closedir(d);
    if (dirs_seen == 1 && found[0] != '\0') {
        snprintf(out, cap, "%s", found);
        return true;
    }
    return false;
}

static void *download_thread_main(void *arg) {
    struct DlJob *job = (struct DlJob *)arg;
    char msg[512];
    char tmp_dl[4200];
    char tmp_out[4200];
    char tmp_dir[4200];
    char candidate[4200];
    char src_dir[4200];
    bool have_tmp_dl = false;
    bool have_tmp_out = false;
    bool have_tmp_dir = false;

    snprintf(tmp_dl, sizeof(tmp_dl), "%s/.deng-dl-XXXXXX", job->parent);
    int fd = mkstemp(tmp_dl);
    if (fd < 0) {
        dl_finish(3, "Could not create a temp file for the download.");
        free(job);
        return NULL;
    }
    close(fd);
    have_tmp_dl = true;

    atomic_store_explicit(&g_dl_cancel, 0, memory_order_relaxed);
    atomic_store_explicit(&g_dl_total, 0, memory_order_relaxed);
    pthread_mutex_lock(&g_dl_mu);
    snprintf(g_dl_tmp, sizeof(g_dl_tmp), "%s", tmp_dl);
    pthread_mutex_unlock(&g_dl_mu);

    // Ask the server for the size first so the UI can show a percentage.
    char head_path[4200];
    snprintf(head_path, sizeof(head_path), "%s/.deng-head-XXXXXX", job->parent);
    int hfd = mkstemp(head_path);
    if (hfd >= 0) {
        close(hfd);
        char *head_argv[] = {
            "curl", "-fsIL",
            "--proto", "=https",
            "--proto-redir", "=https",
            "--max-redirs", "5",
            "--connect-timeout", "15",
            "--max-time", "30",
            job->url,
            NULL,
        };
        int hrc = run_child(head_argv, head_path);
        if (hrc == 0) {
            FILE *hf = fopen(head_path, "r");
            if (hf) {
                char line[512];
                long len = 0;
                while (fgets(line, sizeof(line), hf)) {
                    if (starts_ci(line, "content-length:")) {
                        long parsed = strtol(line + 15, NULL, 10);
                        if (parsed > 0) len = parsed;
                    }
                }
                fclose(hf);
                if (len > 0) atomic_store_explicit(&g_dl_total, len, memory_order_relaxed);
            }
        }
        unlink(head_path);
    }

    char *curl_argv[] = {
        "curl", "-fsSL",
        "--proto", "=https",
        "--proto-redir", "=https",
        "--max-redirs", "5",
        "--connect-timeout", "15",
        "--max-time", "600",
        "--max-filesize", "1073741824",
        job->url,
        "-o", tmp_dl,
        NULL,
    };
    int rc = run_child_cancelable(curl_argv, NULL);
    pthread_mutex_lock(&g_dl_mu);
    g_dl_tmp[0] = '\0';
    pthread_mutex_unlock(&g_dl_mu);
    if (atomic_load_explicit(&g_dl_cancel, memory_order_relaxed)) {
        dl_finish(4, "Download cancelled.");
        goto cleanup;
    }
    if (rc != 0) {
        snprintf(msg, sizeof(msg), "Download failed (curl exit %d). Check your connection.", rc);
        dl_finish(3, msg);
        goto cleanup;
    }

    if (job->kind == 0) {
        // TinyASR: gunzip when the payload is gzip, validate, then rename.
        uint8_t magic[2] = { 0, 0 };
        size_t got = 0;
        int tfd = open(tmp_dl, O_RDONLY | O_NOFOLLOW);
        if (tfd >= 0) {
            while (got < sizeof(magic)) {
                ssize_t r = read(tfd, magic + got, sizeof(magic) - got);
                if (r > 0) got += (size_t)r;
                else if (r < 0 && errno == EINTR) continue;
                else break;
            }
            close(tfd);
        }
        if (got == 2 && magic[0] == 0x1f && magic[1] == 0x8b) {
            snprintf(tmp_out, sizeof(tmp_out), "%s/.deng-dl-XXXXXX", job->parent);
            int ofd = mkstemp(tmp_out);
            if (ofd < 0) {
                dl_finish(3, "Could not create a temp file for unpacking.");
                goto cleanup;
            }
            close(ofd);
            have_tmp_out = true;
            char *gzip_argv[] = { "gzip", "-dc", tmp_dl, NULL };
            int grc = run_child_cancelable(gzip_argv, tmp_out);
            if (atomic_load_explicit(&g_dl_cancel, memory_order_relaxed)) {
                dl_finish(4, "Download cancelled.");
                goto cleanup;
            }
            if (grc != 0) {
                snprintf(msg, sizeof(msg), "Unpacking failed (gzip exit %d).", grc);
                dl_finish(3, msg);
                goto cleanup;
            }
            unlink(tmp_dl);
            have_tmp_dl = false;
            snprintf(candidate, sizeof(candidate), "%s", tmp_out);
        } else {
            snprintf(candidate, sizeof(candidate), "%s", tmp_dl);
        }
        if (!tzf_path_ok(candidate)) {
            dl_finish(3, "Downloaded file is not a valid TinyASR model.");
            goto cleanup;
        }
        // Last cooperative checkpoint before committing the install rename.
        if (atomic_load_explicit(&g_dl_cancel, memory_order_relaxed)) {
            dl_finish(4, "Download cancelled.");
            goto cleanup;
        }
        if (rename(candidate, job->dest) != 0) {
            snprintf(msg, sizeof(msg), "Could not install model: %s", strerror(errno));
            dl_finish(3, msg);
            goto cleanup;
        }
        have_tmp_out = false;
        dl_finish(2, job->dest);
    } else {
        // CT2 zip: pre-validate archive members (symlinks, traversal, count, total size).
        char list_path[4200];
        snprintf(list_path, sizeof(list_path), "%s/.deng-ziplist-XXXXXX", job->parent);
        int lfd = mkstemp(list_path);
        if (lfd < 0) {
            dl_finish(3, "Could not create a temp file to inspect the archive.");
            goto cleanup;
        }
        close(lfd);
        char *list_argv[] = { "unzip", "-Z", "-s", tmp_dl, NULL };
        int lrc = run_child_cancelable(list_argv, list_path);
        if (atomic_load_explicit(&g_dl_cancel, memory_order_relaxed)) {
            unlink(list_path);
            dl_finish(4, "Download cancelled.");
            goto cleanup;
        }
        if (lrc != 0) {
            unlink(list_path);
            snprintf(msg, sizeof(msg), "Could not inspect archive (unzip exit %d).", lrc);
            dl_finish(3, msg);
            goto cleanup;
        }
        FILE *lf = fopen(list_path, "r");
        if (!lf) {
            unlink(list_path);
            dl_finish(3, "Could not read archive listing.");
            goto cleanup;
        }
        const uint64_t MAX_ZIP_MEMBERS = 1024;
        const uint64_t MAX_ZIP_BYTES = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        uint64_t member_count = 0;
        uint64_t total_uncomp = 0;
        bool zip_ok = true;
        char zline[4096];
        while (fgets(zline, sizeof(zline), lf)) {
            // Member lines start with a 10-char mode string (e.g. "-rw-r--r--", "lrwxrwxrwx", "drwxr-xr-x").
            if (strlen(zline) < 20) continue;
            char m0 = zline[0];
            if (m0 != '-' && m0 != '?' && m0 != 'd' && m0 != 'l' && m0 != 'b' && m0 != 'c' && m0 != 'p' && m0 != 's') {
                continue;
            }
            // Reject symlinks and special device/fifo/socket entries.
            if (m0 == 'l' || m0 == 'b' || m0 == 'c' || m0 == 'p' || m0 == 's') {
                zip_ok = false;
                snprintf(msg, sizeof(msg), "Refusing archive containing symlink or special file.");
                break;
            }
            member_count++;
            if (member_count > MAX_ZIP_MEMBERS) {
                zip_ok = false;
                snprintf(msg, sizeof(msg), "Refusing archive with too many entries.");
                break;
            }
            // Parse 8 whitespace-separated columns: mode ver os size type method date time <filename>
            char *p = zline;
            uint64_t entry_size = 0;
            bool parsed_ok = true;
            for (int col = 0; col < 8; col++) {
                while (*p == ' ' || *p == '\t') p++;
                if (*p == '\0' || *p == '\n') { parsed_ok = false; break; }
                char *tok_start = p;
                while (*p && *p != ' ' && *p != '\t' && *p != '\n') p++;
                if (col == 3) {
                    entry_size = strtoull(tok_start, NULL, 10);
                }
            }
            if (!parsed_ok) continue;
            while (*p == ' ' || *p == '\t') p++;
            size_t flen = strlen(p);
            while (flen > 0 && (p[flen - 1] == '\n' || p[flen - 1] == '\r')) p[--flen] = '\0';
            if (flen == 0) continue;
            if (entry_size > MAX_ZIP_BYTES - total_uncomp) {
                zip_ok = false;
                snprintf(msg, sizeof(msg), "Refusing archive exceeding uncompressed size limit.");
                break;
            }
            total_uncomp += entry_size;
            if (p[0] == '/' || p[0] == '\\' || strchr(p, '\\') != NULL) {
                zip_ok = false;
                snprintf(msg, sizeof(msg), "Refusing archive containing unsafe path.");
                break;
            }
            // Reject any ".." path component.
            const char *seg = p;
            while (*seg) {
                if (seg[0] == '.' && seg[1] == '.' && (seg[2] == '/' || seg[2] == '\0')) {
                    zip_ok = false;
                    snprintf(msg, sizeof(msg), "Refusing archive containing path traversal.");
                    break;
                }
                const char *sl = strchr(seg, '/');
                if (!sl) break;
                seg = sl + 1;
            }
            if (!zip_ok) break;
        }
        fclose(lf);
        unlink(list_path);
        if (!zip_ok) {
            dl_finish(3, msg);
            goto cleanup;
        }
        // CT2 zip: extract, locate checkpoint dir, rename it into place.
        snprintf(tmp_dir, sizeof(tmp_dir), "%s/.deng-unzip-XXXXXX", job->parent);
        if (!mkdtemp(tmp_dir)) {
            dl_finish(3, "Could not create a temp folder for extraction.");
            goto cleanup;
        }
        have_tmp_dir = true;
        char *unzip_argv[] = { "unzip", "-o", tmp_dl, "-d", tmp_dir, NULL };
        int urc = run_child_cancelable(unzip_argv, "/dev/null");
        if (atomic_load_explicit(&g_dl_cancel, memory_order_relaxed)) {
            dl_finish(4, "Download cancelled.");
            goto cleanup;
        }
        if (urc != 0) {
            snprintf(msg, sizeof(msg), "Extraction failed (unzip exit %d). Is unzip installed?", urc);
            dl_finish(3, msg);
            goto cleanup;
        }
        if (!locate_ckpt_dir(tmp_dir, src_dir, sizeof(src_dir))) {
            dl_finish(3, "Model archive did not contain a CTranslate2 checkpoint.");
            goto cleanup;
        }
        // Last cooperative checkpoint before committing the install rename.
        if (atomic_load_explicit(&g_dl_cancel, memory_order_relaxed)) {
            dl_finish(4, "Download cancelled.");
            goto cleanup;
        }
        if (rename(src_dir, job->dest) != 0) {
            snprintf(msg, sizeof(msg), "Could not install model: %s", strerror(errno));
            dl_finish(3, msg);
            goto cleanup;
        }
        if (strcmp(src_dir, tmp_dir) != 0) {
            remove_tree_c(tmp_dir);
        }
        have_tmp_dir = false;
        dl_finish(2, job->dest);
    }

cleanup:
    if (have_tmp_dl) unlink(tmp_dl);
    if (have_tmp_out) unlink(tmp_out);
    if (have_tmp_dir) remove_tree_c(tmp_dir);
    free(job);
    return NULL;
}

int32_t deng_download_start(
    const uint8_t *url_ptr, size_t url_len,
    const uint8_t *dest_ptr, size_t dest_len,
    int32_t kind
) {
    if (url_len == 0 || url_len >= 2048 || dest_len == 0 || dest_len >= 3800) {
        return -1;
    }
    struct DlJob *job = (struct DlJob *)calloc(1, sizeof(struct DlJob));
    if (!job) return -1;
    memcpy(job->url, url_ptr, url_len);
    memcpy(job->dest, dest_ptr, dest_len);
    job->kind = kind;
    snprintf(job->parent, sizeof(job->parent), "%s", job->dest);
    char *slash = strrchr(job->parent, '/');
    if (!slash || slash == job->parent) {
        free(job);
        return -1;
    }
    *slash = '\0';

    pthread_mutex_lock(&g_dl_mu);
    if (atomic_load_explicit(&g_dl_state, memory_order_acquire) == 1) {
        pthread_mutex_unlock(&g_dl_mu);
        free(job);
        return 1; // one download at a time
    }
    g_dl_message[0] = '\0';
    g_dl_message_len = 0;
    atomic_store_explicit(&g_dl_state, 1, memory_order_release);
    pthread_mutex_unlock(&g_dl_mu);

    pthread_t th;
    if (pthread_create(&th, NULL, download_thread_main, job) != 0) {
        free(job);
        atomic_store_explicit(&g_dl_state, 0, memory_order_release);
        return -1;
    }
    pthread_detach(th);
    return 0;
}

int32_t deng_download_status(void) {
    return atomic_load_explicit(&g_dl_state, memory_order_acquire);
}

int64_t deng_download_take(uint8_t *out, size_t cap) {
    if (!out || cap == 0) return -1;
    pthread_mutex_lock(&g_dl_mu);
    int32_t st = atomic_load_explicit(&g_dl_state, memory_order_acquire);
    int64_t n = 0;
    if (st == 2 || st == 3 || st == 4) {
        n = (int64_t)(g_dl_message_len < cap ? g_dl_message_len : cap);
        memcpy(out, g_dl_message, (size_t)n);
    }
    g_dl_message[0] = '\0';
    g_dl_message_len = 0;
    atomic_store_explicit(&g_dl_state, 0, memory_order_release);
    pthread_mutex_unlock(&g_dl_mu);
    return n;
}

int32_t deng_download_cancel(void) {
    if (atomic_load_explicit(&g_dl_state, memory_order_acquire) != 1) return 0;
    atomic_store_explicit(&g_dl_cancel, 1, memory_order_relaxed);
    pthread_mutex_lock(&g_dl_mu);
    pid_t pid = g_dl_child;
    pthread_mutex_unlock(&g_dl_mu);
    if (pid > 0) kill(pid, SIGTERM);
    return 0;
}

int32_t deng_download_progress(void) {
    if (atomic_load_explicit(&g_dl_state, memory_order_acquire) != 1) return -1;
    pthread_mutex_lock(&g_dl_mu);
    char path[4200];
    snprintf(path, sizeof(path), "%s", g_dl_tmp);
    pthread_mutex_unlock(&g_dl_mu);
    if (path[0] == '\0') return -1;
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) return -1;
    long total = atomic_load_explicit(&g_dl_total, memory_order_relaxed);
    if (total <= 0) return -1;
    long pct = (long)((double)st.st_size * 100.0 / (double)total);
    if (pct < 0) pct = 0;
    if (pct > 100) pct = 100;
    return (int32_t)pct;
}
