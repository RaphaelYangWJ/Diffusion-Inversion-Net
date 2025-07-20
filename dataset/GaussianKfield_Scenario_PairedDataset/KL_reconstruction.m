load fun.mat
load kl_terms_all.mat

Lx = 127;
Ly = 127;
n = Lx+1;   % row number
m = Ly+1;   % column number

MeanY = 4.0;
VarY = 0.5;
Y = MeanY +fun*kl_terms_matrix;
Kcond=exp(Y);

%绘图示例
ki = Kcond(:,1);
k=reshape(ki,m,n)';

figure;
imagesc(k);
colorbar;
title('K Field Visualization');
xlabel('X-axis');
ylabel('Y-axis');
colormap('jet');
axis equal tight;