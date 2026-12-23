
clc;
clear;
close all;

%% FOLDER PATHS
inputFolder = 'Input_Folder';
outputFolder = 'Output_Folder';

if ~exist(outputFolder, 'dir')
    mkdir(outputFolder);
end

%% LOAD INPUT IMAGES
imds = imageDatastore(inputFolder, ...
    'IncludeSubfolders', true, ...
    'FileExtensions', {'.jpg','.jpeg','.png'});

numImages = numel(imds.Files);

% Store results
imageNames = strings(numImages,1);
crackPercent = zeros(numImages,1);
crackCount = zeros(numImages,1);

%% PROCESS EACH IMAGE
for k = 1:numImages

    img = readimage(imds,k);

    % Convert to grayscale
    grayImg = rgb2gray(img);

    % Gaussian filtering
    filteredImg = imgaussfilt(grayImg,2);

    % Bottom-hat filtering
    se = strel('disk',8);
    bottomHat = imbothat(filteredImg,se);

    % Automatic thresholding
    level = graythresh(bottomHat);
    crackMask = imbinarize(bottomHat,level);

    % Remove small objects
    crackMask = bwareaopen(crackMask,20);

    % Region properties
    stats = regionprops(crackMask,'Area');

    crackCount(k) = numel(stats);

    % Crack percentage
    crackPercent(k) = ...
        100 * nnz(crackMask) / numel(crackMask);

    % Highlight cracks in red
    resultImg = imoverlay(img,crackMask,[1 0 0]);

    % Save processed image
    [~,name,~] = fileparts(imds.Files{k});

    imageNames(k) = string(name);

    outputName = fullfile(outputFolder, ...
        ['marked_' name '.jpg']);

    imwrite(resultImg,outputName);

end

%% SAVE CSV RESULTS
results = table(imageNames,crackCount,crackPercent);

csvFile = fullfile(outputFolder,'results.csv');

writetable(results,csvFile);

disp('Crack detection completed.');

%% GENERATE HTML INSPECTION REPORT

htmlFile = fullfile(outputFolder,'inspection_report.html');

fid = fopen(htmlFile,'w');

fprintf(fid,'<html><head>');
fprintf(fid,'<title>Bridge Inspection Report</title>');

fprintf(fid,['<style>' ...
    'body{font-family:Arial;background:#f2f4f7;' ...
    'padding:25px;color:#222;}' ...
    '.card{background:white;padding:18px;' ...
    'margin:15px 0;border-radius:10px;}' ...
    '.image{width:100%%;max-width:500px;' ...
    'border-radius:8px;}' ...
    '.grid{display:grid;grid-template-columns:' ...
    'repeat(auto-fit,minmax(280px,1fr));gap:15px;}' ...
    '</style>']);

fprintf(fid,'</head><body>');

fprintf(fid,'<h1>Bridge Inspection Dashboard</h1>');

fprintf(fid,'<div class="card">');
fprintf(fid,'<h2>Inspection Summary</h2>');

fprintf(fid,'<p>Images processed: %d</p>',numImages);

fprintf(fid,'<p>Average detected crack area: %.2f%%</p>', ...
    mean(crackPercent));

fprintf(fid,'</div>');

fprintf(fid,'<h2>Processed Images</h2>');
fprintf(fid,'<div class="grid">');

for k = 1:numImages

    imageFile = ['marked_' char(imageNames(k)) '.jpg'];

    fprintf(fid,'<div class="card">');

    fprintf(fid,'<h3>%s</h3>',char(imageNames(k)));

    fprintf(fid,'<img class="image" src="%s">',imageFile);

    fprintf(fid,'<p>Crack regions: %d</p>',crackCount(k));

    fprintf(fid,'<p>Detected crack area: %.2f%%</p>', ...
        crackPercent(k));

    % Illustrative thresholds; calibrate before use
    if crackPercent(k) < 1
        severity = 'Low detected crack area';
    elseif crackPercent(k) < 3
        severity = 'Moderate detected crack area';
    else
        severity = 'High detected crack area';
    end

    fprintf(fid,'<h3>%s</h3>',severity);

    fprintf(fid,'</div>');

end

fprintf(fid,'</div>');

fprintf(fid,'<p>Note: This is an image-based screening result, ');

fprintf(fid,'not a structural safety assessment.</p>');

fprintf(fid,'</body></html>');

fclose(fid);

%% OPEN WEBPAGE
web(htmlFile,'-browser');

disp('Inspection webpage generated successfully.');
