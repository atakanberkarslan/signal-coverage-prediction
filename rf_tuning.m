% Training Random Forest
load X_train.mat;
load Y_train.mat;
load X_val.mat;
load Y_val.mat;

n_trees = [2,4,8,12,16,20,25,30,50,100,150];
n_predts = 1:width(X);
n_minleaf = [1,4,8,16,20];
n_maxspl = [50,100,200,500,1000,2000];

[N_TR, N_PR, N_ML, N_MX] = ndgrid(n_trees,n_predts,n_minleaf,n_maxspl);

grid_hyperpr = [N_TR(:),N_PR(:),N_ML(:),N_MX(:)];

n_sample = 100;

rand_idx = randperm(length(grid_hyperpr), n_sample);

rand_srch = grid_hyperpr(rand_idx,:);

loss_val = zeros(length(rand_srch),1);

for i=1:length(rand_srch)
    rf_mdl = TreeBagger(rand_srch(i,1), X_train, Y_train, Method="regression", ...
        NumPredictorsToSample=rand_srch(i,2), MinLeafSize=rand_srch(i,3), MaxNumSplits=rand_srch(i,4));
    y_pred = predict(rf_mdl,X_val);
    loss_val(i) = sqrt(mean((Y_val-y_pred).^2));
    fprintf("(%d) Parameters: [%d %d %d %d], RMSE: %.4f\n",i,rand_srch(i,1),rand_srch(i,2),rand_srch(i,3),rand_srch(i,4),loss_val(i));
end

[min_loss, min_idx] = min(loss_val);

param_opt_rf = rand_srch(min_idx,:);

fprintf("Min Loss: %.4f at Parameters: [%d %d %d %d]\n",min_loss,rand_srch(min_idx,1),rand_srch(min_idx,2),rand_srch(min_idx,3),rand_srch(min_idx,4));

save("rf_opt_parameters","param_opt_rf");