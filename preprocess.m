Data = readtable("LTE combined data.csv");
load Cork_cleaned.mat;

Data = Data(~any(ismissing(Data),2),:);

cell_lon = Data.ServingCell_Lon;
cell_lat = Data.ServingCell_Lat;

min_lat = 51.8260;
max_lat = 51.9616;
min_lon = -8.6596;
max_lon = -8.2524;

lat_filt_idx = (cell_lat>min_lat) & (cell_lat<max_lat);
lon_filt_idx = (cell_lon>min_lon) & (cell_lon<max_lon);

filtered_samples_idx = (lat_filt_idx & lon_filt_idx);

Data_X = Data(filtered_samples_idx,:);

Data_X = Data_X(Data_X.Latitude<max_lat,:);

Data_X = Data_X1;

timestamp = Data_X.Timestamp;

time = datetime(timestamp,"InputFormat","yyyy.MM.dd_HH.mm.ss");

time_d = weekday(time);
time_h = hour(time);
long = Data_X.Longitude;
latt = Data_X.Latitude;
speed = Data_X.Speed;
operator = categorical(Data_X.Operatorname);
cellID = Data_X.CellID;
RSRP = Data_X.RSRP;
dist = Data_X.ServingCell_Distance;
path = categorical(Data_X.path);


time_d_sin = sin(2*pi*time_d/max(time_d));
time_d_cos = cos(2*pi*time_h/max(time_h));

time_h_sin = sin(2*pi*time_h/max(time_h));
time_h_cos = cos(2*pi*time_h/max(time_h));

cell_lat_f = Data_X.ServingCell_Lat;
cell_lon_f = Data_X.ServingCell_Lon;

cell_locations_all = [cell_lat_f, cell_lon_f];

[loc_unq_cell,~,idx_loq_unq] = unique(cell_locations_all,"rows");

dist_cells = zeros(length(loc_unq_cell),length(loc_unq_cell));

for i=1:length(loc_unq_cell)
    dist_cells(:,i) = distance(loc_unq_cell(:,1),loc_unq_cell(:,2),loc_unq_cell(i,1),loc_unq_cell(i,2),referenceSphere("earth","meter"));
end

threshold = 1;

clust = linkage(dist_cells, "single");

clust_idx = cluster(clust,"cutoff",threshold,"criterion","distance");

for i=1:length(loc_unq_cell)
    idx_cor_lat = (Data_X.ServingCell_Lat == loc_unq_cell(i,1)) ;
    idx_cor_lon = (Data_X.ServingCell_Lon == loc_unq_cell(i,2)) ;
    idx_cor = (idx_cor_lat & idx_cor_lon);
    cellID(idx_cor) = clust_idx(i);
end

FM_w_R = table(time_d_sin, time_d_cos, time_h_sin, time_h_cos, long, latt, speed, operator, cellID, dist, path, RSRP);

% number of unique cells
[cellid_unq, idx_cell] = unique(cellID);


cell_loc = zeros(length(cellid_unq),3);
cell_loc(:,1) = cellid_unq;
cell_loc(:,2) = cell_lon_f(idx_cell); % Serving Cell Longitude
cell_loc(:,3) = cell_lat_f(idx_cell); % Serving Cell Latitude

cell_table = table(cell_loc(:,1),cell_loc(:,2),cell_loc(:,3), VariableNames={'cellid','longitude','latitude'});

for i=1:length(cell_loc)
    cell_table.mstfreq_op(i) = mode(operator(cell_loc(i) == cellID));
    cell_table.mstfreq_path(i) = mode(path(cell_loc(i) == cellID));
    cell_table.median_speed(i) = median(speed(cell_loc(i) == cellID));
end

% probability based

prob = cell(length(cell_loc),3); 


for i=1:length(cell_loc)
    [op_unq, ~, op_idx] = unique(operator(cell_loc(i) == cellID));
    count_op = accumarray(op_idx,1);
    prob_op = count_op/sum(count_op);
    prob{i,1} = op_unq;
    prob{i,2} = prob_op;
    
    [path_unq,~,path_idx] = unique(path(cell_loc(i) == cellID));
    count_path = accumarray(path_idx,1);
    prob_path = count_path/sum(count_path);
    prob{i,3} = path_unq;
    prob{i,4} = prob_path;
    
    [speed_unq,~,speed_idx] =  unique(speed(cell_loc(i) == cellID));
    count_speed = accumarray(speed_idx,1);
    prob_speed = count_speed/sum(count_speed);
    if isscalar(speed_unq)
        prob{i,5} = {0};
    else
        prob{i,5} = speed_unq;
    end
    prob{i,6} = prob_speed;
end

% Training, Validation, and Test sets

X = FM_w_R(:,1:end-1);
Y = FM_w_R(:,end);

% 80% Train+Validation + 20% Test
n = size(X,1);
idx_shuffle = randperm(n);
X = X(idx_shuffle,:);
Y = Y(idx_shuffle,:);

cv = cvpartition(size(X,1), "Holdout", 0.2);
trainval_idx = training(cv);
test_idx = test(cv);


X_trainval = X(trainval_idx,:);

Y_trainval = Y(trainval_idx,:);


% 70% training, 10% validation, 10% test 

cv_val = cvpartition(size(X_trainval,1), "Holdout",1/8);

train_idx = training(cv_val);
val_idx = test(cv_val);

X_train = X(train_idx,:);
Y_train = Y(train_idx,:);

X_val = X(val_idx,:);
Y_val = Y(val_idx,:);

X_test = X(test_idx,:);
Y_test = Y(test_idx,:);

var_name = X.Properties.VariableNames;

% Kolmogorov-Smirnov test to check if distributions are similiar
dist_test = zeros(9,3);

for i=[1,2,3,4,5,6,7,9,10]
    htt = kstest2(X_train.(var_name{i}),X_test.(var_name{i}));
    htv = kstest2(X_train.(var_name{i}),X_val.(var_name{i}));
    htev = kstest2(X_val.(var_name{i}),X_test.(var_name{i}));
    dist_test(i,1) = htt;
    dist_test(i,2) = htv;
    dist_test(i,3) = htev;
end

Y_train = table2array(Y_train);
Y_val = table2array(Y_val);
Y_test = table2array(Y_test);

save("X_train","X_train");
save("X_val","X_val");
save("X_test","X_test");
save("Y_train","Y_train");
save("Y_val","Y_val");
save("Y_test","Y_test");
