const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const test_step = b.step("test", "Run all tests");
    const test_filter = b.option([]const u8, "test-filter", "Run tests whose names contain this text");
    const test_filters: []const []const u8 = if (test_filter) |filter| &.{filter} else &.{};

    if (target.result.os.tag == .linux) {
        const bench_tests = b.addTest(.{
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/bench_decode.zig"),
                .target = target,
                .optimize = optimize,
            }),
            .filters = test_filters,
        });
        test_step.dependOn(&b.addRunArtifact(bench_tests).step);
    }

    const weights_mod = b.addModule("augur-weights", .{
        .root_source_file = b.path("lib/augur-weights.zig"),
        .target = target,
        .optimize = optimize,
    });

    const weights_mod_tests = b.addTest(.{ .root_module = weights_mod, .filters = test_filters });
    const run_weights_mod_tests = b.addRunArtifact(weights_mod_tests);
    test_step.dependOn(&run_weights_mod_tests.step);

    const tokenizer_mod = b.addModule("augur-tokenizer", .{
        .root_source_file = b.path("lib/augur-tokenizer.zig"),
        .target = target,
        .optimize = optimize,
    });
    tokenizer_mod.addImport("augur-weights", weights_mod);

    const tokenizer_mod_tests = b.addTest(.{ .root_module = tokenizer_mod, .filters = test_filters });
    const run_tokenizer_mod_tests = b.addRunArtifact(tokenizer_mod_tests);
    test_step.dependOn(&run_tokenizer_mod_tests.step);

    const chat_mod = b.addModule("augur-chat", .{
        .root_source_file = b.path("lib/augur-chat.zig"),
        .target = target,
        .optimize = optimize,
    });
    chat_mod.addImport("augur-tokenizer", tokenizer_mod);

    const chat_mod_tests = b.addTest(.{ .root_module = chat_mod, .filters = test_filters });
    const run_chat_mod_tests = b.addRunArtifact(chat_mod_tests);
    test_step.dependOn(&run_chat_mod_tests.step);

    const serve_mod = b.addModule("augur-serve", .{
        .root_source_file = b.path("lib/augur-serve.zig"),
        .target = target,
        .optimize = optimize,
    });
    serve_mod.addImport("augur-chat", chat_mod);
    serve_mod.addImport("augur-tokenizer", tokenizer_mod);

    const serve_mod_tests = b.addTest(.{ .root_module = serve_mod, .filters = test_filters });
    const run_serve_mod_tests = b.addRunArtifact(serve_mod_tests);
    test_step.dependOn(&run_serve_mod_tests.step);

    const vulcan = b.dependency("vulcan", .{
        .target = target,
        .optimize = optimize,
    });
    const anvil = b.dependency("anvil", .{
        .target = target,
        .optimize = optimize,
    });

    const mod = b.addModule("augur", .{
        .root_source_file = b.path("lib/augur.zig"),
        .target = target,
        .optimize = optimize,
    });
    mod.addImport("augur-weights", weights_mod);
    mod.addImport("augur-tokenizer", tokenizer_mod);
    mod.addImport("augur-chat", chat_mod);
    mod.addImport("vulcan-ir", vulcan.module("vulcan-ir"));
    mod.addImport("vulcan-target", vulcan.module("vulcan-target"));
    mod.addImport("vulcan-gpu", vulcan.module("vulcan-gpu"));
    mod.addImport("anvil", anvil.module("anvil"));

    if (target.result.os.tag == .linux) {
        const transfers = b.createModule(.{
            .root_source_file = b.path("src/bench_transfers.zig"),
            .target = target,
            .optimize = optimize,
        });
        transfers.addImport("anvil", anvil.module("anvil"));
        const probe = b.addExecutable(.{ .name = "bench-transfers", .root_module = transfers });
        const measure = b.addRunArtifact(probe);
        measure.has_side_effects = true;
        b.step("bench-transfers", "Measure synchronous NVIDIA transfers through Anvil").dependOn(&measure.step);
    }

    const mod_tests = b.addTest(.{ .root_module = mod, .filters = test_filters });
    const run_mod_tests = b.addRunArtifact(mod_tests);
    test_step.dependOn(&run_mod_tests.step);

    // Never cached, and a missing card is a failure here.
    const card_tests = b.addTest(.{ .root_module = mod, .filters = &.{"NVIDIA"} });
    const run_card_tests = b.addRunArtifact(card_tests);
    run_card_tests.setEnvironmentVariable("AUGUR_NEED_CARD", "1");
    run_card_tests.has_side_effects = true;
    b.step("test-gpu", "Run the tests that need an NVIDIA card").dependOn(&run_card_tests.step);

    const fleet_mod = b.addModule("augur-fleet", .{
        .root_source_file = b.path("lib/augur-fleet.zig"),
        .target = target,
        .optimize = optimize,
    });
    fleet_mod.addImport("augur", mod);
    fleet_mod.addImport("augur-tokenizer", tokenizer_mod);
    fleet_mod.addImport("augur-chat", chat_mod);
    fleet_mod.addImport("augur-serve", serve_mod);

    const fleet_mod_tests = b.addTest(.{ .root_module = fleet_mod, .filters = test_filters });
    const run_fleet_mod_tests = b.addRunArtifact(fleet_mod_tests);
    test_step.dependOn(&run_fleet_mod_tests.step);

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    exe_mod.addImport("augur", mod);
    exe_mod.addImport("augur-weights", weights_mod);
    exe_mod.addImport("augur-tokenizer", tokenizer_mod);
    exe_mod.addImport("augur-chat", chat_mod);
    exe_mod.addImport("augur-serve", serve_mod);
    exe_mod.addImport("augur-fleet", fleet_mod);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = exe_mod, .filters = test_filters })).step);

    const cli_mod = b.createModule(.{
        .root_source_file = b.path("src/cli.zig"),
        .target = target,
        .optimize = optimize,
    });
    const cli_mod_tests = b.addTest(.{ .root_module = cli_mod, .filters = test_filters });
    test_step.dependOn(&b.addRunArtifact(cli_mod_tests).step);

    const output_mod = b.createModule(.{
        .root_source_file = b.path("src/output.zig"),
        .target = target,
        .optimize = optimize,
    });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = output_mod, .filters = test_filters })).step);

    const repl_mod = b.createModule(.{
        .root_source_file = b.path("src/repl.zig"),
        .target = target,
        .optimize = optimize,
    });
    repl_mod.addImport("augur-chat", chat_mod);
    repl_mod.addImport("augur-serve", serve_mod);
    const repl_mod_tests = b.addTest(.{ .root_module = repl_mod, .filters = test_filters });
    test_step.dependOn(&b.addRunArtifact(repl_mod_tests).step);

    const exe = b.addExecutable(.{ .name = "augur", .root_module = exe_mod });
    b.installArtifact(exe);

    const run = b.addRunArtifact(exe);
    run.addPassthruArgs();
    b.step("run", "Run the augur driver").dependOn(&run.step);

    const nemo_check_mod = b.createModule(.{
        .root_source_file = b.path("lib/augur/nemo_check.zig"),
        .target = target,
        .optimize = optimize,
    });
    nemo_check_mod.addImport("augur", mod);
    nemo_check_mod.addImport("augur-weights", weights_mod);
    const nemo_check = b.addExecutable(.{ .name = "nemo-check", .root_module = nemo_check_mod });
    const run_nemo_check = b.addRunArtifact(nemo_check);
    run_nemo_check.addPassthruArgs();
    b.step("nemo-check", "Run the Mistral 5 Nano checkpoint check, pass the model directory after --").dependOn(&run_nemo_check.step);

    b.step("install-nemo-check", "Install the Mistral 5 Nano checkpoint check").dependOn(&b.addInstallArtifact(nemo_check, .{}).step);

    const qwen_check_mod = b.createModule(.{
        .root_source_file = b.path("lib/augur/qwen_check.zig"),
        .target = target,
        .optimize = optimize,
    });
    qwen_check_mod.addImport("augur", mod);
    qwen_check_mod.addImport("augur-weights", weights_mod);
    const qwen_check = b.addExecutable(.{ .name = "qwen-check", .root_module = qwen_check_mod });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = qwen_check_mod, .filters = test_filters })).step);
    b.step("qwen-check", "Install the Qwen3.8-Flash-Next checkpoint check").dependOn(&b.addInstallArtifact(qwen_check, .{}).step);

    const llama_check_mod = b.createModule(.{
        .root_source_file = b.path("lib/augur/llama_check.zig"),
        .target = target,
        .optimize = optimize,
    });
    llama_check_mod.addImport("augur", mod);
    llama_check_mod.addImport("augur-weights", weights_mod);
    const llama_check = b.addExecutable(.{ .name = "llama-check", .root_module = llama_check_mod });
    b.step("llama-check", "Install the dense checkpoint check").dependOn(&b.addInstallArtifact(llama_check, .{}).step);
}
