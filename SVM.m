load optimized_svm_model.mat;
load X_train.mat;
load Y_train.mat;
load X_val.mat;
load Y_val.mat;
load X_test.mat;
load Y_test.mat;

function y = rmse(y_true,y_pred)
    err = y_true-y_pred;
    y = sqrt(mean(err.^2));
end

function y = r2(y_true,y_pred)
    err = y_true-y_pred;
    y = 1 - (sum(err.^2))/(sum((y_true-mean(y_true)).^2));
end

function y = mape(y_true,y_pred)
    err = y_true-y_pred;
    y = mean(abs(err./y_true))*100;
end

svm_mdl_opt = fitrsvm(X_train, Y_train, ...
    'KernelFunction', 'rbf', ...
    'BoxConstraint', 0.27579, ...
    'KernelScale', 0.13104, ...
    'Epsilon', 0.04042, ...
    'standardize', true, ...
    'Solver', 'SMO');

y_pred_train = predict(svm_mdl_opt, X_train);
y_pred_val = predict(svm_mdl_opt, X_val);
y_pred_test = predict(svm_mdl_opt, X_test);

err_train = Y_train - y_pred_train;
err_val = Y_val - y_pred_val;
err_test = Y_test - y_pred_test;

rmse_train = rmse(Y_train, y_pred_train);
rmse_val = rmse(Y_val, y_pred_val);
rmse_test = rmse(Y_test, y_pred_test);

r2_train = r2(Y_train, y_pred_train);
r2_val = r2(Y_val, y_pred_val);
r2_test = r2(Y_test, y_pred_test);

mape_train = mape(Y_train, y_pred_train);
mape_val = mape(Y_val, y_pred_val);
mape_test = mape(Y_test, y_pred_test);

eval_tbl = table(["TRAIN";"VAL";"TEST"], [rmse_train; rmse_val; rmse_test], [r2_train; r2_val; r2_test], [mape_train; mape_val; mape_test], ...
    VariableNames={'SET','RMSE','R2','MAPE'});

disp(eval_tbl);

figure;
scatter(Y_test,y_pred_test, "filled");
xlabel("Actual");
ylabel("Predicted");
title("Actual vs. Predicted Plot (SVM, Test Set)");
hold on
plot(min(Y_test):max(Y_test),min(Y_test):max(Y_test),"r-");
legend("Predicted","Ideal");
hold off

figure;
scatter(Y_test, err_test, "filled");
xlabel("Actual");
ylabel("Residual");
title("Residual Plot (SVM, Test Set)");
yline(0,"r-");
