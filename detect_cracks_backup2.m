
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


%% PROCESS EACH IMAGE USING SAM + CRACK DETECTION

for k = 1:numImages

    img = readimage(imds,k);

    % Ensure RGB image
    if size(img,3) == 1
        img = repmat(img,1,1,3);
    elseif size(img,3) == 4
        img = img(:,:,1:3);
    end

    % Generate SAM masks for this image
    [masks,scores] = imsegsam(img, ...
        ModelName="sam2-large", ...
        PointGridSize=[32 32], ...
        NumCropLevels=1, ...
        ScoreThreshold=0.8, ...
        MinObjectArea=500, ...
        ExecutionEnvironment="auto");

    
% Select the most likely bridge region using stricter geometry

bestMask = false(size(img,1),size(img,2));
bestScore = 0;

imageHeight = size(img,1);
imageWidth = size(img,2);

for j = 1:masks.NumObjects

    candidate = false(imageHeight,imageWidth);
    candidate(masks.PixelIdxList{j}) = true;

    % Examine every connected component in this SAM mask
    CC = bwconncomp(candidate);
    stats = regionprops(CC, ...
        'Area','BoundingBox','Centroid');

    for r = 1:numel(stats)

        box = stats(r).BoundingBox;

        widthRatio = box(3)/imageWidth;
        heightRatio = box(4)/imageHeight;
        aspectRatio = box(3)/max(box(4),1);

        areaRatio = stats(r).Area/(imageHeight*imageWidth);
        centerY = stats(r).Centroid(2)/imageHeight;

        % Reject regions that do not resemble a bridge
        if widthRatio > 0.35 && ...
           heightRatio < 0.40 && ...
           aspectRatio > 2.5 && ...
           areaRatio > 0.015 && ...
           areaRatio < 0.45 && ...
           centerY > 0.20 && centerY < 0.80

            % Prefer wide, horizontal regions near image centre
            centerScore = 1 - abs(centerY - 0.5);

            score = widthRatio * aspectRatio * ...
                    areaRatio * centerScore;

            if score > bestScore
                bestScore = score;

                bestMask = false(imageHeight,imageWidth);
                bestMask(CC.PixelIdxList{r}) = true;
            end
        end
    end
end


    % Stop if SAM did not find a suitable bridge
    if ~any(bestMask(:))
        warning('No suitable bridge mask found in image %d',k);
        continue;
    end

    % Restrict crack detection to bridge pixels
    grayImg = rgb2gray(img);
    grayImg(~bestMask) = 0;

    filteredImg = imgaussfilt(grayImg,2);

    se = strel('disk',8);
    bottomHat = imbothat(filteredImg,se);

    level = graythresh(bottomHat(bestMask));
    crackMask = imbinarize(bottomHat,level);

    % Exclude all pixels outside the bridge
    % Remove bridge boundary to avoid false crack detection
innerMask = imerode(bestMask,strel('disk',40));

% Keep detected cracks only inside the bridge
% Keep detections only inside the bridge
crackMask = crackMask & innerMask;

% Remove small noise
crackMask = bwareaopen(crackMask,80);

% Remove long straight horizontal and vertical markings
% Remove long straight markings
CC = bwconncomp(crackMask);

stats = regionprops(CC, 'Area', 'Eccentricity', 'MajorAxisLength');

for j = 1:CC.NumObjects
    if stats(j).Eccentricity > 0.98 && stats(j).MajorAxisLength > 40
        crackMask(CC.PixelIdxList{j}) = 0;
    end
end
    % Calculate crack measurements
    stats = regionprops(crackMask,'Area');
    crackCount(k) = numel(stats);

    crackPercent(k) = ...
        100 * nnz(crackMask) / max(nnz(bestMask),1);

    % Mark detected cracks in red
    resultImg = imoverlay(img,crackMask,[1 0 0]);

    % Save output
    [~,name,~] = fileparts(imds.Files{k});
    imageNames(k) = string(name);

    outputName = fullfile(outputFolder,['marked_' name '.jpg']);
    imwrite(resultImg,outputName);

    fprintf('Processed image %d of %d\n',k,numImages);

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
