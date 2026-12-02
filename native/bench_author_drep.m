function bench_author_drep(workdir)
% Call the unmodified DREP.m from the supplied LAMDA archive.
    addpath(workdir);
    x = load(fullfile(workdir, 'inputs.mat'));
    seeds = x.seeds;
    repeats = 5;
    orders = zeros(ceil(size(x.H, 2) / 2), numel(seeds));
    seconds = zeros(repeats, numel(seeds));
    for j = 1:numel(seeds)
        H = x.H(:, :, j);
        y = x.y(:, j);
        orders(:, j) = DREP(H, y, 0.25);
        for r = 1:repeats
            clock = tic;
            measured = DREP(H, y, 0.25);
            seconds(r, j) = toc(clock);
            assert(isequal(measured, orders(:, j)));
        end
    end
    matlab_version = version();
    save(fullfile(workdir, 'results.mat'), 'orders', 'seconds', 'seeds', 'matlab_version');
end
