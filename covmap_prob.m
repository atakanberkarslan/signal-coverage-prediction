% Coverage Map

res = 100; % resolution
lat_grid = linspace(min_lat,max_lat,res);
long_grid = linspace(min_lon,max_lon,res);

[LON, LAT] = meshgrid(long_grid,lat_grid);

day_sin_grid = mean(X.time_d_sin);
day_cos_grid = mean(X.time_d_cos);
hour_sin_grid = mean(X.time_h_sin);
hour_cos_grid = mean(X.time_h_cos);
cellid_grid = mode(X.cellID);

lon_tbl = LON(:);
lat_tbl = LAT(:);
d_sin_tbl = repmat(day_sin_grid , res*res, 1);
d_cos_tbl = repmat(day_cos_grid, res*res, 1);
h_sin_tbl = repmat(hour_sin_grid, res*res, 1);
h_cos_tbl = repmat(hour_cos_grid, res*res, 1);
cellid_tbl = repmat(cellid_grid, res*res, 1);

% distance calc

dist_all = zeros(res*res,size(cell_loc,1));


for j=1:length(cell_loc)
    dist_all(:,j) = distance(lat_tbl(:),lon_tbl(:),cell_loc(j,3),cell_loc(j,2),referenceSphere("earth","meter"));
end

[dist_tbl, cell_grid_idx] = min(dist_all,[],2);

op_tbl = cell_table.mstfreq_op(cell_grid_idx);