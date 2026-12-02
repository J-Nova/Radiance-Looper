/* arch_test_stream_stubs.cpp -- Radiance Looper (docs/LOOP.md): the two device-stream calls the loop's
 * adapter upload makes (loop_declare), for the stock arch_test, whose recording fakes
 * (tests/arch_fakes.h) do not define them. arch_test compiles the qwen4exp plugin's source into
 * itself but never sets an adapter, so the loop is off there and these are never called; they only
 * resolve the link. loop_graph_test, which does upload, defines its own. */
#include "rad_device.h"

extern "C" int rad_stream_create(RadStream* out, int) {
    if (out) *out = nullptr;
    return 0;
}
extern "C" void rad_stream_destroy(RadStream) {}
