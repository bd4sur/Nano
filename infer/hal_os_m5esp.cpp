#include "platform.h"
#include "hal_os.h"

#include <sys/time.h>
#include <Arduino.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#if defined(CONFIG_IDF_TARGET_ESP32P4)
#include "freertos/idf_additions.h"
#include "esp_heap_caps.h"
#endif

#include <M5Unified.h>

// ---------------- 延时 / 时间戳 ----------------

void sleep_in_ms(uint32_t ms) {
    delay(ms);
}

uint64_t get_timestamp_in_ms() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (uint64_t)tv.tv_sec * 1000 + (uint64_t)tv.tv_usec / 1000;
}

// 优雅关机：通过 PMIC（Core2: AXP192 / CoreS3: AXP2101，M5.Power 已封装板型差异）切断整机全部电源。
// 成功时本函数不返回（设备已断电）；若仍然返回，说明断电未生效（如 USB 供电时），
// 返回 -1 由调用方提示关机失败。
int32_t graceful_shutdown() {
    sleep_in_ms(500); // 让“正在安全关机”提示在屏幕上停留片刻
    M5.Power.powerOff(); // 切断所有电源输出
    sleep_in_ms(1000); // 等待断电生效；仍在运行则判定失败
    return -1;
}

// 设置 RTC 时间
void set_sys_time(
    int32_t year, int32_t month, int32_t day, int32_t hour, int32_t minute, int32_t second
) {
    M5.Rtc.setDateTime( { { year, month, day }, { hour, minute, second } } );
}

// ---------------- 任务抽象（FreeRTOS 实现） ----------------

int32_t platform_task_create(platform_task_func_t func, const char *name,
                             uint32_t stack_bytes, void *arg, int32_t priority,
                             int32_t core, platform_task_handle_t *out_handle) {
    TaskHandle_t handle = NULL;
    BaseType_t ok;
    if (core >= 0) {
        ok = xTaskCreatePinnedToCore(func, name, stack_bytes, arg,
                                     (UBaseType_t)priority, &handle, (BaseType_t)core);
    }
    else {
        ok = xTaskCreate(func, name, stack_bytes, arg,
                         (UBaseType_t)priority, &handle);
    }
    if (ok != pdPASS) return -1;
    if (out_handle) *out_handle = (platform_task_handle_t)handle;
    return 0;
}

void platform_task_delete_self(void) {
    vTaskDelete(NULL);
}

void platform_task_delete(platform_task_handle_t handle) {
    if (handle) vTaskDelete((TaskHandle_t)handle);
}

void platform_task_delay_ms(uint32_t ms) {
    vTaskDelay(pdMS_TO_TICKS(ms));
}

// ---------------- 大栈同步执行 ----------------

typedef struct {
    platform_stack_func_t fn;
    void *arg;
} Platform_Stack_Job;

#define PLATFORM_STACK_WORKER_PRIORITY (2)

#if defined(CONFIG_IDF_TARGET_ESP32P4)
// P4: 内部 RAM 在进入主菜单后会被 74 个 App 的扫描碎片化，逐次申请 32KB 任务栈会失败。
// 用 PSRAM 栈建立一个常驻 worker，串行执行所有大栈回调。
#define PLATFORM_STACK_WORKER_BYTES (32768)

static StaticSemaphore_t s_stack_mutex_storage;
static SemaphoreHandle_t s_stack_mutex = NULL;
static StaticSemaphore_t s_stack_done_storage;
static SemaphoreHandle_t s_stack_done = NULL;
static StaticQueue_t s_stack_queue_storage;
static uint8_t s_stack_queue_items[sizeof(Platform_Stack_Job)];
static QueueHandle_t s_stack_queue = NULL;
static TaskHandle_t s_stack_worker = NULL;
static uint32_t s_stack_worker_bytes = 0;

static void platform_stack_worker_main(void *arg) {
    (void)arg;
    Platform_Stack_Job job;
    for (;;) {
        if (xQueueReceive(s_stack_queue, &job, portMAX_DELAY) == pdTRUE) {
            job.fn(job.arg);
            xSemaphoreGive(s_stack_done);
        }
    }
}

static int32_t platform_stack_worker_init(uint32_t stack_bytes) {
    if (s_stack_worker != NULL) {
        return (stack_bytes <= s_stack_worker_bytes) ? 0 : -1;
    }
    if (stack_bytes > PLATFORM_STACK_WORKER_BYTES) return -1;

    if (s_stack_mutex == NULL) {
        s_stack_mutex = xSemaphoreCreateMutexStatic(&s_stack_mutex_storage);
    }
    if (s_stack_done == NULL) {
        s_stack_done = xSemaphoreCreateBinaryStatic(&s_stack_done_storage);
    }
    if (s_stack_queue == NULL) {
        s_stack_queue = xQueueCreateStatic(1, sizeof(Platform_Stack_Job),
                                           s_stack_queue_items, &s_stack_queue_storage);
    }
    if (s_stack_mutex == NULL || s_stack_done == NULL || s_stack_queue == NULL) return -1;

    BaseType_t created = xTaskCreateWithCaps(
        platform_stack_worker_main,
        "platform_stack",
        PLATFORM_STACK_WORKER_BYTES,
        NULL,
        PLATFORM_STACK_WORKER_PRIORITY,
        &s_stack_worker,
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
    );
    if (created != pdPASS || s_stack_worker == NULL) {
        s_stack_worker = NULL;
        return -1;
    }
    s_stack_worker_bytes = PLATFORM_STACK_WORKER_BYTES;
    printf("platform_stack: ready stack=%u psram\n", (unsigned)s_stack_worker_bytes);
    return 0;
}
#endif

int32_t platform_run_with_stack(platform_stack_func_t fn, void *arg, uint32_t stack_bytes) {
    if (fn == NULL || stack_bytes == 0) return -1;

#if defined(CONFIG_IDF_TARGET_ESP32P4)
    if (platform_stack_worker_init(stack_bytes) != 0) return -1;
    xSemaphoreTake(s_stack_mutex, portMAX_DELAY);
    Platform_Stack_Job job = { .fn = fn, .arg = arg };
    bool sent = (xQueueSend(s_stack_queue, &job, portMAX_DELAY) == pdTRUE);
    if (sent) {
        xSemaphoreTake(s_stack_done, portMAX_DELAY);
    }
    xSemaphoreGive(s_stack_mutex);
    return sent ? 0 : -1;
#else
    SemaphoreHandle_t done = xSemaphoreCreateBinary();
    if (done == NULL) return -1;

    typedef struct {
        Platform_Stack_Job job;
        SemaphoreHandle_t done;
    } Platform_PerCall_Job;
    Platform_PerCall_Job call = { { fn, arg }, done };

    TaskHandle_t task = NULL;
    BaseType_t created = xTaskCreate(
        [](void *p) {
            Platform_PerCall_Job *c = (Platform_PerCall_Job *)p;
            c->job.fn(c->job.arg);
            xSemaphoreGive(c->done);
            vTaskDelete(NULL);
        },
        "platform_stack",
        stack_bytes,
        &call,
        PLATFORM_STACK_WORKER_PRIORITY,
        &task
    );
    if (created != pdPASS) {
        vSemaphoreDelete(done);
        return -1;
    }
    xSemaphoreTake(done, portMAX_DELAY);
    vSemaphoreDelete(done);
    return 0;
#endif
}

// ---------------- 互斥量 ----------------

int32_t platform_mutex_create(platform_mutex_handle_t *out_handle) {
    if (out_handle == NULL) return -1;
    SemaphoreHandle_t handle = xSemaphoreCreateMutex();
    if (handle == NULL) return -1;
    *out_handle = (platform_mutex_handle_t)handle;
    return 0;
}

void platform_mutex_lock(platform_mutex_handle_t handle) {
    if (handle) xSemaphoreTake((SemaphoreHandle_t)handle, portMAX_DELAY);
}

void platform_mutex_unlock(platform_mutex_handle_t handle) {
    if (handle) xSemaphoreGive((SemaphoreHandle_t)handle);
}

void platform_mutex_destroy(platform_mutex_handle_t handle) {
    if (handle) vSemaphoreDelete((SemaphoreHandle_t)handle);
}

// 振动马达已移至 hal_misc（hal_misc_m5esp.cpp）
