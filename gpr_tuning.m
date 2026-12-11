load X_train.mat;
load Y_train.mat;
load X_val.mat;
load Y_val.mat;
load X_test.mat;
load Y_test.mat;

n_samples = 1000;

train_ds_idx = randperm(size(X_train,1),n_samples);
X_train = X_train(train_ds_idx,:);
Y_train = Y_train(train_ds_idx);

test_ds_idx = randperm(size(X_test,1), n_samples);
X_test = X_test(test_ds_idx,:);
Y_test = Y_test(test_ds_idx);

gpr_mdl = fitrgp(X_train, Y_train, "OptimizeHyperparameters", {'BasisFunction','Sigma','Standardize'});

gpr_param = gpr_mdl.ModelParameters;

param_opt_gpr = cell(4);

param_opt_gpr{1} = gpr_param.BasisFunction;
param_opt_gpr{2} = gpr_param.KernelFunction;
param_opt_gpr{3} = gpr_param.Sigma;
param_opt_gpr{4} = gpr_param.Standardize;

param_opt_gpr = cell2table(param_opt_gpr);
save("gpr_opt_parameters","param_opt_gpr");