load X_train.mat
load Y_train.mat
load X_test.mat
load Y_test.mat

data = X_train;
lat = data.latt;
lon = data.long;
z = Y_train;

grid_size = 0.00001;  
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
bin_edges = linspace(0, max_dist, 30);  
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

x_t = X_test.long - mean(lon_downsampled);
y_t = X_test.latt - mean(lat_downsampled);
test = [x_t, y_t];

% testing
D_test = pdist2([x y], [x_t y_t], 'euclidean');
gamma_test = exp_model(fitted_params, D_test);
gamma_data_data_aug = [gamma_data_data, ones(n,1); ones(1,n), 0];
rhs_test = [gamma_test; ones(1,size(gamma_test,2))];

weights_test = gamma_data_data_aug \ rhs_test;
size(weights_test(1:end-1,:))
z_pred_test = weights_test(1:end-1,:)' * z_downsampled;

residuals_test = Y_test - z_pred_test;

RMSE_test = sqrt(mean(residuals_test.^2));

SS_total_t = sum((Y_test  - mean(Y_test)).^2);
SS_residual_t = sum(residuals_test.^2);
R2_test = 1 - (SS_residual_t/SS_total_t);

denominator_t = abs(Y_test);
denominator_t(denominator_t == 0) = eps;

absolute_percentage_errors_t = abs(residuals_test) ./ denominator_t;
MAPE_test = mean(absolute_percentage_errors_t) * 100;

fprintf('Test Performance Metrics:\n');
fprintf('RMSE: %.4f\n', RMSE_test);
fprintf('R²: %.4f\n', R2_test);
fprintf('MAPE: %.2f%%\n', MAPE_test);

figure;
surf(lon_grid, lat_grid, z_grid, 'EdgeColor', 'none');
xlabel('Longitude');
ylabel('Latitude');
zlabel('RSRP (dBm)');
title(sprintf('Ordinary Kriging Interpolation (Test Set)'));
colormap jet;
cb = colorbar;
hold on;
scatter3(X_test.long, X_test.latt, z_pred_test, 30, 'k', 'filled');
legend("Kriging Surface","Test Predictions", location="best");
hold off;
lim = cb.Limits;
save("colorlimits.mat","lim");

figure;
scatter(Y_test,z_pred_test, "filled");
xlabel("Actual");
ylabel("Predicted");
title("Actual vs. Predicted Plot (OK, Test Set)");
hold on
plot(min(Y_test):max(Y_test),min(Y_test):max(Y_test),"r-");
legend("Predicted","Ideal");
hold off

figure;
scatter(Y_test, residuals_test, "filled");
xlabel("Actual");
ylabel("Residual");
title("Residual Plot (OK, Test Set)");
yline(0,"r-");
