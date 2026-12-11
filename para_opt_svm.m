load X_train.mat;
load Y_train.mat;
load X_val.mat;
load Y_val.mat;

rng(42); 
sample_idx = randperm(size(X_train, 1), 2000);
X_train = X_train(sample_idx, :);
Y_train = Y_train(sample_idx, :);

SVMModel = fitrsvm(X_train, Y_train, 'OptimizeHyperparameters', 'auto');

y_pred = predict(SVMModel, X_val);
rmse = sqrt(mean((Y_val - y_pred).^2));
fprintf('Validation RMSE: %.4f\n', rmse);

save("optimized_svm_model.mat", "SVMModel");