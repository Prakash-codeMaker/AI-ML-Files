#include <stddef.h>
#include <stdint.h>
#include "tinyasr.h"

#if defined(_WIN32)
#define SOVEREIGN_EXPORT __declspec(dllexport)
#elif defined(__GNUC__)
#define SOVEREIGN_EXPORT __attribute__((visibility("default")))
#else
#define SOVEREIGN_EXPORT
#endif

/* Small stable bridge for Python ctypes. TinyASR's upstream C API remains the
 * only inference implementation; these wrappers only expose its objects. */

SOVEREIGN_EXPORT uint32_t sovereign_tinyasr_version(void) {
    return tinyasr_version();
}

SOVEREIGN_EXPORT void *sovereign_tinyasr_load(const char *asr_path, const char *vad_path,
                             uint32_t threads, char *err, size_t err_len) {
    tinyasr_models *models = tinyasr_load_file(asr_path, vad_path, err, err_len);
    if (models != NULL) {
        tinyasr_set_threads(models, threads);
    }
    return (void *)models;
}

SOVEREIGN_EXPORT uint32_t sovereign_tinyasr_lang_count(void *models) {
    return tinyasr_lang_count((const tinyasr_models *)models);
}

SOVEREIGN_EXPORT const char *sovereign_tinyasr_lang(void *models, uint32_t index) {
    return tinyasr_lang((const tinyasr_models *)models, index);
}

SOVEREIGN_EXPORT void sovereign_tinyasr_free(void *models) {
    tinyasr_free((tinyasr_models *)models);
}

SOVEREIGN_EXPORT void *sovereign_tinyasr_file_new(void *models, const char *language,
                                  uint32_t beam, char *err, size_t err_len) {
    return (void *)tinyasr_file_new(
        (const tinyasr_models *)models, language, beam, err, err_len
    );
}

SOVEREIGN_EXPORT void sovereign_tinyasr_file_push(void *file, const float *pcm, size_t count) {
    tinyasr_file_push((tinyasr_file *)file, pcm, count);
}

SOVEREIGN_EXPORT void sovereign_tinyasr_file_finish(void *file) {
    tinyasr_file_finish((tinyasr_file *)file);
}

SOVEREIGN_EXPORT const char *sovereign_tinyasr_file_next(void *file) {
    return tinyasr_file_next((tinyasr_file *)file);
}

SOVEREIGN_EXPORT void sovereign_tinyasr_file_free(void *file) {
    tinyasr_file_free((tinyasr_file *)file);
}
