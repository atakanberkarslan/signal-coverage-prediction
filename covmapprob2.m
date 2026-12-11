load colorlimits.mat

n_of_repeat = 150;
coveragemap = zeros(res,res,n_of_repeat );

path_tbl =  categorical(zeros(length(cell_grid_idx),1));
speed_tbl = zeros(length(cell_grid_idx),1);

for j=1:n_of_repeat 
   
    for i=1:length(cell_grid_idx)
        path_tbl(i) = randsample(prob{cell_grid_idx(i),3},1,true,prob{cell_grid_idx(i),4}(:));
        speed_tbl_i= randsample(prob{cell_grid_idx(i),5},1,true,prob{cell_grid_idx(i),6}(:));
        if isa(speed_tbl_i,'cell')
            speed_tbl(i) = cell2mat(speed_tbl_i);
        else
            speed_tbl(i) = speed_tbl_i;
        end
    end
    
    grid_tbl = table(d_sin_tbl,d_cos_tbl, h_sin_tbl,h_cos_tbl, lon_tbl, lat_tbl, speed_tbl,op_tbl,cellid_tbl,dist_tbl,path_tbl, ...
        'VariableNames',{'time_d_sin', 'time_d_cos', 'time_h_sin', 'time_h_cos', 'long', 'latt', 'speed', 'operator', 'cellID', 'dist', 'path'});
    
    covmap_pred = predict(rf_mdl_opt,grid_tbl);
    
    coveragemap(:,:,j) = reshape(covmap_pred, res, res);
end

coveragemap_mean = mean(coveragemap,3);

figure;
pcolor(LON,LAT,coveragemap_mean);
shading interp;
colormap("jet");
colorbar
caxis(lim);
xlabel("Longitude");
ylabel("Latitude");
title("Signal Coverage Map (RSRP), Cork, Ireland");

figure;
geoscatter(lat_tbl, lon_tbl, 20, coveragemap_mean(:),"filled");
colormap("jet");
colorbar
caxis(lim);
title("Signal Coverage Map (RSRP), Cork, Ireland");
geobasemap satellite 

figure;
surf(LON,LAT,coveragemap_mean);
shading interp;
colormap("jet");
colorbar
caxis(lim);
xlabel("Longitude");
ylabel("Latitude");
zlabel("RSRP [dBm]");
title("Signal Coverage Map, Cork, Ireland");

figure;
geoscatter(loc_unq_cell(:,1), loc_unq_cell(:,2), 20, "filled");
title("Spatial Distribution of Cells, Cork, Ireland");

figure;
geoscatter(X.latt(:), X.long(:), 20, Y.RSRP, "filled");
colormap("jet");
colorbar
caxis(lim);
title("Location of RSRP Measurements, Cork, Ireland");