load X_train.mat
load Y_train.mat
data = X_train;
lat = data.latt;
lon = data.long;
z = Y_train;

grid_size = 0.002;  
lat_edges = min(lat):grid_size:max(lat);
lon_edges = min(lon):grid_size:max(lon);

[~, ~, lat_idx] = histcounts(lat, lat_edges);
[~, ~, lon_idx] = histcounts(lon, lon_edges);

[unique_bins, ~, ic] = unique([lat_idx, lon_idx], 'rows');
lat_downsampled = accumarray(ic, lat, [], @mean);
lon_downsampled = accumarray(ic, lon, [], @mean);
z_downsampled = accumarray(ic, z, [], @mean);

valid_idx = ~isnan(lat_downsampled) & ~isnan(lon_downsampled) & ~isnan(z_downsampled);
lat_downsampled = lat_downsampled(valid_idx);
lon_downsampled = lon_downsampled(valid_idx);
z_downsampled = z_downsampled(valid_idx);

x = lon_downsampled - mean(lon_downsampled);
y = lat_downsampled - mean(lat_downsampled);

[lon_grid, lat_grid] = meshgrid(linspace(min(lon_downsampled), max(lon_downsampled), 100), ...
                       linspace(min(lat_downsampled), max(lat_downsampled), 100));

xg = lon_grid(:) - mean(lon_downsampled);
yg = lat_grid(:) - mean(lat_downsampled);

D = pdist2([x y], [x y], 'euclidean');
Z_diff = pdist2(z_downsampled, z_downsampled, @(a,b) (a-b).^2);

max_dist = max(D(:));
bin_edges = linspace(0, max_dist, 15);  
[N, ~, bin] = histcounts(D(:), bin_edges);
mean_Z_diff = accumarray(bin, Z_diff(:), [length(bin_edges)-1 1], @mean, NaN);

valid_bins = ~isnan(mean_Z_diff);
v_distance = (bin_edges(1:end-1) + bin_edges(2:end)) / 2;  
v_distance = v_distance(valid_bins);
v_val = mean_Z_diff(valid_bins) / 2;

exp_model = @(params, h) params(1) + params(2)*(1 - exp(-h/params(3)));

initial_params = [0.1, 1, 10];  
lb = [0, 0, 0];  
ub = [Inf, Inf, Inf];  
fitted_params = lsqcurvefit(exp_model, initial_params, v_distance(:), v_val(:), lb, ub);

vstruct.model = 'exponential';
vstruct.nugget = fitted_params(1);
vstruct.sill = fitted_params(2);
vstruct.range = fitted_params(3);
vstruct.distance = v_distance;
vstruct.val = v_val;

D_data_grid = pdist2([x y], [xg yg], 'euclidean');
gamma_data_grid = exp_model(fitted_params, D_data_grid);
gamma_data_data = exp_model(fitted_params, D);

n = length(z_downsampled);
gamma_data_data_aug = [gamma_data_data, ones(n,1); ones(1,n), 0];
rhs = [gamma_data_grid; ones(1, size(gamma_data_grid,2))];

weights = gamma_data_data_aug \ rhs;
lambda = weights(1:end-1, :);
mu = weights(end, :);

z_pred = lambda' * z_downsampled;
z_grid = reshape(z_pred, size(lon_grid));

D_data_data = pdist2([x y], [x y], 'euclidean');
gamma_data_data = exp_model(fitted_params, D_data_data);
gamma_data_data_aug = [gamma_data_data, ones(n,1); ones(1,n), 0];
rhs_data = [zeros(n,1); 1];
weights_data = gamma_data_data_aug \ rhs_data;
z_pred_at_data = weights_data(1:end-1)' * z_downsampled;
size(z_pred_at_data)
residuals = z_downsampled - z_pred_at_data';
RMSE = sqrt(mean(residuals.^2));
SS_total = sum((z_downsampled - mean(z_downsampled)).^2);
SS_residual = sum(residuals.^2);
R2 = 1 - (SS_residual/SS_total);
denominator = abs(z_downsampled);
denominator(denominator == 0) = eps;
absolute_percentage_errors = abs(residuals) ./ denominator;
MAPE = mean(absolute_percentage_errors) * 100;

fprintf('Performance Metrics:\n');
fprintf('RMSE: %.4f\n', RMSE);
fprintf('R²: %.4f\n', R2);
fprintf('MAPE: %.2f%%\n', MAPE);

figure;
surf(lon_grid, lat_grid, z_grid, 'EdgeColor', 'none');
xlabel('Longitude');
ylabel('Latitude');
zlabel('RSRP (dBm)');
title(sprintf('Ordinary Kriging Interpolation\nRMSE=%.2f, R²=%.2f, MAPE=%.1f%%', RMSE, R2, MAPE));
colormap jet;
colorbar;
hold on;
scatter3(lon_downsampled, lat_downsampled, z_downsampled, 30, 'k', 'filled');
hold off;