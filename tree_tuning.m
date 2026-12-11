% Training Random Forest
load X_train.mat;
load Y_train.mat;
load X_val.mat;
load Y_val.mat;

prune = ["on","off"];
n_minprsize = [2,4,8,16,32,64,100];
n_minleaf = [1,4,8,16,20];
n_maxspl = [50,100,200,500,1000,2000];

[N_PRU, N_PR, N_ML, N_MX] = ndgrid(prune,n_minprsize,n_minleaf,n_maxspl);

grid_hyperpr = table(N_PRU(:),N_PR(:),N_ML(:),N_MX(:));

n_sample = 100;

rand_idx = randperm(height(grid_hyperpr), n_sample);

rand_srch = grid_hyperpr(rand_idx,:);

loss_val = zeros(height(rand_srch),1);

for i=1:height(rand_srch)
    tr_mdl = fitrtree(X_train, Y_train, Prune=rand_srch.Var1(i), MinParentSize=rand_srch.Var2(2), ...
        MinLeafSize=rand_srch.Var3(i), MaxNumSplits=rand_srch.Var4(i));
    y_pred = predict(tr_mdl,X_val);
    loss_val(i) = sqrt(mean((Y_val-y_pred).^2));
    fprintf("(%d) Parameters: [%s %d %d %d], RMSE: %.4f\n",i,rand_srch.Var1(i),rand_srch.Var2(i), ...
        rand_srch.Var3(i),rand_srch.Var4(i),loss_val(i));
end

[min_loss, min_idx] = min(loss_val);

param_opt_tr = rand_srch(min_idx,:);

fprintf("Min Loss: %.4f at Parameters: [%s %d %d %d]\n",min_loss,rand_srch.Var1(min_idx),rand_srch.Var2(min_idx), ...
    rand_srch.Var3(min_idx), rand_srch.Var4(min_idx));

save("tr_opt_parameters","param_opt_tr");